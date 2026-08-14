/*
 * vkd3d-proton WiCi runtime texture paging adapter.
 *
 * This file is an overlay for libs/vkd3d/. The owning d3d12_resource keeps
 * VkDeviceMemory ownership; the Vulkan layer only selects resources and
 * invokes these callbacks.
 */

#define VKD3D_DBG_CHANNEL VKD3D_DBG_CHANNEL_API

#include "vkd3d_private.h"

/* The paging callback owns queue_gate for the whole migration transaction.
 * Tell the queue wrapper that submissions from this callback thread are
 * internal migration work, so it must not recursively take the read side of
 * the same gate. Other threads still block on queue_gate normally. */
void vkd3d_wici_paging_gate_set_owner(
        struct d3d12_device *device, bool owner);

enum vkd3d_wici_paging_state
{
    VKD3D_WICI_PAGING_RESIDENT,
    VKD3D_WICI_PAGING_OUT,
    VKD3D_WICI_PAGING_EVICTED,
    VKD3D_WICI_PAGING_IN,
};

enum vkd3d_wici_rtas_op_kind
{
    VKD3D_WICI_RTAS_BUILD,
    VKD3D_WICI_RTAS_COPY,
};

struct vkd3d_wici_rtas_op
{
    uint64_t serial;
    uint64_t resource_id;
    enum vkd3d_wici_rtas_op_kind kind;
    VkAccelerationStructureKHR dst;
    VkAccelerationStructureBuildGeometryInfoKHR build_info;
    VkAccelerationStructureGeometryKHR *geometries;
    VkAccelerationStructureBuildRangeInfoKHR *ranges;
    VkCopyAccelerationStructureInfoKHR copy_info;
    void *serialized_data;
    VkDeviceSize serialized_size;
};

struct vkd3d_wici_rtas_index_entry
{
    struct hash_map_entry entry;
    VkAccelerationStructureKHR dst;
    size_t index;
};

enum vkd3d_wici_paging_op_kind
{
    VKD3D_WICI_PAGING_OP_IMAGE,
    VKD3D_WICI_PAGING_OP_BUFFER,
};

struct vkd3d_wici_paging_op
{
    enum vkd3d_wici_paging_op_kind kind;
    union
    {
        struct d3d12_resource *resource;
        struct vkd3d_memory_allocation *allocation;
    } u;
    VkDeviceSize shadow_offset;
    VkDeviceSize backing_offset;
    HRESULT result;
};

struct vkd3d_wici_paging_batch
{
    uint32_t phase;
    struct vkd3d_wici_paging_op *ops;
    size_t op_count;
    size_t op_capacity;
    VkCommandPool command_pool;
    VkCommandBuffer command_buffer;
    uint64_t logical_bytes;
    uint64_t begin_time_ns;
};

static uint32_t vkd3d_wici_rtas_index_hash(const void *key)
{
    return hash_uint64((uint64_t)(uintptr_t)
            *(const VkAccelerationStructureKHR *)key);
}

static bool vkd3d_wici_rtas_index_compare(const void *key,
        const struct hash_map_entry *entry)
{
    const struct vkd3d_wici_rtas_index_entry *index_entry =
            (const void *)entry;
    return index_entry->dst == *(const VkAccelerationStructureKHR *)key;
}

static bool vkd3d_wici_rebuild_rtas_index(struct d3d12_device *device)
{
    struct vkd3d_wici_rtas_index_entry entry;
    size_t i;

    if (!device->wici_residency.rtas_index_initialized)
    {
        hash_map_init(&device->wici_residency.rtas_index,
                vkd3d_wici_rtas_index_hash,
                vkd3d_wici_rtas_index_compare, sizeof(entry));
        device->wici_residency.rtas_index_initialized = true;
    }
    else
    {
        hash_map_clear(&device->wici_residency.rtas_index);
    }
    memset(&entry, 0, sizeof(entry));
    for (i = 0; i < device->wici_residency.rtas_op_count; i++)
    {
        entry.dst = device->wici_residency.rtas_ops[i].dst;
        entry.index = i;
        if (!hash_map_insert(&device->wici_residency.rtas_index,
                &entry.dst, &entry.entry))
            return false;
    }
    return true;
}

static bool vkd3d_wici_insert_rtas_index(struct d3d12_device *device,
        VkAccelerationStructureKHR dst, size_t index)
{
    struct vkd3d_wici_rtas_index_entry entry;

    if (!device->wici_residency.rtas_index_initialized)
    {
        hash_map_init(&device->wici_residency.rtas_index,
                vkd3d_wici_rtas_index_hash,
                vkd3d_wici_rtas_index_compare, sizeof(entry));
        device->wici_residency.rtas_index_initialized = true;
    }
    memset(&entry, 0, sizeof(entry));
    entry.dst = dst;
    entry.index = index;
    return hash_map_insert(&device->wici_residency.rtas_index,
            &entry.dst, &entry.entry) != NULL;
}

static unsigned int vkd3d_wici_rtas_capture_skip_logs;

static void vkd3d_wici_log_rtas_capture_skip(const char *reason,
        D3D12_GPU_VIRTUAL_ADDRESS dst_va,
        const VkAccelerationStructureBuildGeometryInfoKHR *build_info)
{
    if (__atomic_fetch_add(&vkd3d_wici_rtas_capture_skip_logs, 1,
            __ATOMIC_RELAXED) >= 32)
        return;
    INFO("WiCi RTAS capture skipped reason=%s, dst_va=%"PRIx64
            ", dst=%p, geometries=%u, info_pnext=%p.\n", reason,
            dst_va,
            (void *)(uintptr_t)(build_info ?
                    build_info->dstAccelerationStructure : 0),
            build_info ? build_info->geometryCount : 0,
            build_info ? build_info->pNext : NULL);
}

static void vkd3d_wici_free_rtas_op(struct vkd3d_wici_rtas_op *op)
{
    vkd3d_free(op->geometries);
    vkd3d_free(op->ranges);
    vkd3d_free(op->serialized_data);
    memset(op, 0, sizeof(*op));
}

static struct vkd3d_memory_allocation *vkd3d_wici_allocation_from_va(
        struct d3d12_device *device, D3D12_GPU_VIRTUAL_ADDRESS va)
{
    const struct vkd3d_unique_resource *resource;

    if (!va)
        return NULL;
    resource = vkd3d_va_map_deref(&device->memory_allocator.va_map, va);
    if (!resource)
        return NULL;
    return CONTAINING_RECORD(resource,
            struct vkd3d_memory_allocation, resource);
}

static struct vkd3d_wici_rtas_op *vkd3d_wici_find_rtas_op(
        struct d3d12_device *device, VkAccelerationStructureKHR dst)
{
    struct vkd3d_wici_rtas_index_entry *entry;

    if (!device->wici_residency.rtas_index_initialized &&
            !vkd3d_wici_rebuild_rtas_index(device))
        return NULL;
    entry = (void *)hash_map_find(&device->wici_residency.rtas_index, &dst);
    return entry && entry->index < device->wici_residency.rtas_op_count
            ? &device->wici_residency.rtas_ops[entry->index] : NULL;
}

static struct vkd3d_wici_rtas_op *vkd3d_wici_upsert_rtas_op(
        struct d3d12_device *device, VkAccelerationStructureKHR dst)
{
    struct vkd3d_wici_rtas_op *op;

    if ((op = vkd3d_wici_find_rtas_op(device, dst)))
    {
        /* The normal restore path uses Vulkan RTAS serialization.  Build
         * geometry/range recipes are therefore not needed in the per-frame
         * hot path.  Preserve a previous checkpoint until the next EVICT
         * replaces it, but discard any legacy replay recipe. */
        vkd3d_free(op->geometries);
        vkd3d_free(op->ranges);
        op->geometries = NULL;
        op->ranges = NULL;
        memset(&op->build_info, 0, sizeof(op->build_info));
        memset(&op->copy_info, 0, sizeof(op->copy_info));
        return op;
    }
    if (!vkd3d_array_reserve((void **)&device->wici_residency.rtas_ops,
            &device->wici_residency.rtas_op_capacity,
            device->wici_residency.rtas_op_count + 1,
            sizeof(*device->wici_residency.rtas_ops)))
        return NULL;
    op = &device->wici_residency.rtas_ops[
            device->wici_residency.rtas_op_count++];
    memset(op, 0, sizeof(*op));
    op->dst = dst;
    if (!vkd3d_wici_insert_rtas_index(device, dst,
            device->wici_residency.rtas_op_count - 1))
    {
        device->wici_residency.rtas_op_count--;
        return NULL;
    }
    return op;
}

bool vkd3d_wici_capture_rtas_build(struct d3d12_device *device,
        D3D12_GPU_VIRTUAL_ADDRESS dst_va,
        const VkAccelerationStructureBuildGeometryInfoKHR *build_info,
        const VkAccelerationStructureGeometryKHR *geometries,
        const VkAccelerationStructureBuildRangeInfoKHR *ranges)
{
    struct vkd3d_memory_allocation *allocation;
    struct vkd3d_wici_rtas_op *op;

    if (!device->wici_residency.enabled || !build_info ||
            !build_info->dstAccelerationStructure ||
            !build_info->geometryCount || !geometries || !ranges)
    {
        vkd3d_wici_log_rtas_capture_skip("invalid-input", dst_va,
                build_info);
        return false;
    }
    allocation = vkd3d_wici_allocation_from_va(device, dst_va);
    if (!allocation || !allocation->wici_registered)
    {
        vkd3d_wici_log_rtas_capture_skip(allocation ?
                "allocation-not-pageable" : "allocation-not-found",
                dst_va, build_info);
        return false;
    }
    pthread_mutex_lock(&device->mutex);
    if (!(op = vkd3d_wici_upsert_rtas_op(device,
            build_info->dstAccelerationStructure)))
    {
        pthread_mutex_unlock(&device->mutex);
        return false;
    }
    op->serial = ++device->wici_residency.rtas_op_serial;
    op->kind = VKD3D_WICI_RTAS_BUILD;
    op->resource_id = allocation->wici_resource_id;
    op->dst = build_info->dstAccelerationStructure;
    op->build_info.type = build_info->type;
    allocation->wici_rtas_recreatable = true;
    pthread_mutex_unlock(&device->mutex);
    TRACE("WiCi tracked serializable RTAS build resource=%"PRIu64
            ", dst=%p.\n", allocation->wici_resource_id,
            (void *)(uintptr_t)build_info->dstAccelerationStructure);
    return true;
}

bool vkd3d_wici_capture_rtas_copy(struct d3d12_device *device,
        D3D12_GPU_VIRTUAL_ADDRESS dst_va,
        const VkCopyAccelerationStructureInfoKHR *copy_info)
{
    struct vkd3d_memory_allocation *allocation;
    struct vkd3d_wici_rtas_op *source;
    struct vkd3d_wici_rtas_op *op;

    if (!device->wici_residency.enabled || !copy_info || copy_info->pNext ||
            !copy_info->src || !copy_info->dst ||
            (copy_info->mode != VK_COPY_ACCELERATION_STRUCTURE_MODE_CLONE_KHR &&
             copy_info->mode != VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR))
        return false;
    allocation = vkd3d_wici_allocation_from_va(device, dst_va);
    if (!allocation || !allocation->wici_registered)
        return false;

    pthread_mutex_lock(&device->mutex);
    source = vkd3d_wici_find_rtas_op(device, copy_info->src);
    if (!(op = vkd3d_wici_upsert_rtas_op(device, copy_info->dst)))
    {
        pthread_mutex_unlock(&device->mutex);
        return false;
    }
    op->serial = ++device->wici_residency.rtas_op_serial;
    op->resource_id = allocation->wici_resource_id;
    op->kind = VKD3D_WICI_RTAS_COPY;
    op->dst = copy_info->dst;
    op->build_info.type = source ? source->build_info.type :
            VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    allocation->wici_rtas_recreatable = true;
    pthread_mutex_unlock(&device->mutex);
    TRACE("WiCi tracked serializable RTAS copy resource=%"PRIu64
            ", src=%p, dst=%p.\n", allocation->wici_resource_id,
            (void *)(uintptr_t)copy_info->src,
            (void *)(uintptr_t)copy_info->dst);
    return true;
}

void vkd3d_wici_forget_rtas(struct d3d12_device *device,
        VkAccelerationStructureKHR acceleration_structure)
{
    struct vkd3d_wici_rtas_op *op;

    if (!acceleration_structure)
        return;
    pthread_mutex_lock(&device->mutex);
    if ((op = vkd3d_wici_find_rtas_op(device, acceleration_structure)))
    {
        /* Keep the index slot as a tombstone. Reusing the same Vulkan handle
         * revives this record in upsert without rebuilding the whole table.
         * Checkpoint scans ignore dst == VK_NULL_HANDLE. */
        vkd3d_free(op->geometries);
        vkd3d_free(op->ranges);
        vkd3d_free(op->serialized_data);
        op->geometries = NULL;
        op->ranges = NULL;
        op->serialized_data = NULL;
        op->serialized_size = 0;
        op->dst = VK_NULL_HANDLE;
    }
    pthread_mutex_unlock(&device->mutex);
}

static void vkd3d_wici_notify_paging(struct d3d12_resource *resource,
        uint32_t operation, int64_t sparse_delta, int64_t shadow_delta)
{
    WiciResidencyPagingEvent event;

    if (!resource->wici_registered ||
            !resource->device->wici_residency.record_paging_event)
        return;

    memset(&event, 0, sizeof(event));
    event.struct_size = sizeof(event);
    event.abi_version = WICI_RESIDENCY_ABI_VERSION;
    event.resource_id = resource->wici_resource_id;
    event.bytes = resource->wici_backing_size;
    event.sparse_bound_delta = sparse_delta;
    event.host_backing_delta = shadow_delta;
    event.operation = operation;
    resource->device->wici_residency.record_paging_event(
            resource->device->vk_device, &event);
}

static void vkd3d_wici_notify_buffer_paging(
        struct d3d12_device *device,
        struct vkd3d_memory_allocation *allocation,
        uint32_t operation, int64_t sparse_delta, int64_t host_delta)
{
    WiciResidencyPagingEvent event;

    if (!allocation->wici_registered ||
            !device->wici_residency.record_paging_event)
        return;

    memset(&event, 0, sizeof(event));
    event.struct_size = sizeof(event);
    event.abi_version = WICI_RESIDENCY_ABI_VERSION;
    event.resource_id = allocation->wici_resource_id;
    event.bytes = allocation->wici_bind_size;
    event.sparse_bound_delta = sparse_delta;
    event.host_backing_delta = host_delta;
    event.operation = operation;
    device->wici_residency.record_paging_event(device->vk_device, &event);
}

static struct vkd3d_memory_allocation *
vkd3d_wici_acquire_buffer_allocation(
        struct d3d12_device *device, uint64_t resource_id)
{
    struct vkd3d_memory_allocation *allocation;

    pthread_mutex_lock(&device->mutex);
    for (allocation = device->wici_residency.buffer_allocations;
            allocation; allocation = allocation->wici_next)
    {
        if (allocation->wici_resource_id != resource_id)
            continue;
        vkd3d_atomic_uint32_increment(&allocation->wici_inflight_count,
                vkd3d_memory_order_release);
        break;
    }
    pthread_mutex_unlock(&device->mutex);
    return allocation;
}

static void vkd3d_wici_release_buffer_allocation(
        struct vkd3d_memory_allocation *allocation)
{
    vkd3d_atomic_uint32_decrement(&allocation->wici_inflight_count,
            vkd3d_memory_order_release);
}

HRESULT vkd3d_wici_bind_sparse_buffer_memory(
        struct d3d12_device *device, VkBuffer buffer,
        VkDeviceMemory memory, VkDeviceSize size,
        uint64_t *init_timeline_value)
{
    struct vkd3d_queue *vkd3d_queue = device->internal_sparse_queue;
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;
    VkSparseBufferMemoryBindInfo buffer_info;
    VkSparseMemoryBind bind;
    VkTimelineSemaphoreSubmitInfo timeline_info;
    VkQueue vk_queue;
    bool acquired_queue = false;
    VkBindSparseInfo bind_info;
    uint64_t signal_value;
    VkResult vr = VK_SUCCESS;

    if (init_timeline_value)
        *init_timeline_value = 0;

    memset(&bind, 0, sizeof(bind));
    bind.resourceOffset = 0;
    bind.size = size;
    bind.memory = memory;
    bind.memoryOffset = 0;

    memset(&buffer_info, 0, sizeof(buffer_info));
    buffer_info.buffer = buffer;
    buffer_info.bindCount = 1;
    buffer_info.pBinds = &bind;

    memset(&bind_info, 0, sizeof(bind_info));
    bind_info.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO;
    bind_info.bufferBindCount = 1;
    bind_info.pBufferBinds = &buffer_info;

    if (device->wici_residency.paging_phase_active)
        vk_queue = vkd3d_queue->vk_queue;
    else
    {
        if (!(vk_queue = vkd3d_queue_acquire(vkd3d_queue)))
            return E_FAIL;
        acquired_queue = true;
    }

    signal_value = 0;
    if (!device->wici_residency.paging_phase_active)
    {
        signal_value = device->sparse_init_timeline_value + 1;
        memset(&timeline_info, 0, sizeof(timeline_info));
        timeline_info.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        timeline_info.waitSemaphoreValueCount = 1;
        timeline_info.pWaitSemaphoreValues = &device->sparse_init_timeline_value;
        timeline_info.signalSemaphoreValueCount = 1;
        timeline_info.pSignalSemaphoreValues = &signal_value;
        bind_info.pNext = &timeline_info;
        bind_info.waitSemaphoreCount = 1;
        bind_info.pWaitSemaphores = &device->sparse_init_timeline;
        bind_info.signalSemaphoreCount = 1;
        bind_info.pSignalSemaphores = &device->sparse_init_timeline;
    }

    vr = VK_CALL(vkQueueBindSparse(
            vk_queue, 1, &bind_info, VK_NULL_HANDLE));
    if (vr == VK_SUCCESS)
    {
        if (device->wici_residency.paging_phase_active)
        {
            if (!device->wici_residency.paging_batch_bind_active)
                vr = VK_CALL(vkQueueWaitIdle(vk_queue));
        }
        else
        {
            device->sparse_init_timeline_value = signal_value;
            if (init_timeline_value)
                *init_timeline_value = signal_value;
            if (acquired_queue)
            {
                vkd3d_queue_release(vkd3d_queue);
                acquired_queue = false;
            }
            vkd3d_add_wait_to_all_queues(device,
                    device->sparse_init_timeline, signal_value);
        }
    }
    if (acquired_queue)
        vkd3d_queue_release(vkd3d_queue);
    return hresult_from_vk_result(vr);
}

HRESULT vkd3d_wici_track_buffer_allocation(
        struct d3d12_device *device,
        struct vkd3d_memory_allocation *allocation)
{
    WiciResidencyResourceInfo info;
    VkResult vr;

    if (!device->wici_residency.enabled ||
            !(allocation->flags &
                    VKD3D_ALLOCATION_FLAG_WICI_PAGEABLE_BUFFER) ||
            !device->device_info.pageable_device_memory_features.
                    pageableDeviceLocalMemory ||
            !device->device_info.memory_priority_features.memoryPriority ||
            !(device->memory_properties.memoryTypes[
                    allocation->device_allocation.vk_memory_type].
                    propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
        return S_OK;

    memset(&info, 0, sizeof(info));
    info.struct_size = sizeof(info);
    info.abi_version = WICI_RESIDENCY_ABI_VERSION;
    /* Keep synthetic heap IDs disjoint from d3d12_resource cookie IDs. */
    info.resource_id = (1ull << 63) |
            ((uint64_t)allocation->resource.cookie.index + 1ull);
    info.logical_size = allocation->wici_bind_size;
    /* A global buffer spans the complete dedicated allocation even for mixed
     * D3D12 heaps. Treat the VkDeviceMemory allocation as the paging unit so
     * placed buffers, acceleration structures, and image pages sharing that
     * heap all receive the same driver residency priority. */
    info.kind = WICI_RESIDENCY_RESOURCE_BUFFER;
    info.eviction_class = WICI_RESIDENCY_EVICTION_DYNAMIC_DIRTY;
    info.flags = WICI_RESIDENCY_RESOURCE_SPARSE |
            WICI_RESIDENCY_RESOURCE_HOST_MIGRATABLE |
            WICI_RESIDENCY_RESOURCE_DEVICE_ADDRESS;
    info.buffer = allocation->resource.vk_buffer;
    info.buffer_usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

    vr = device->wici_residency.register_resource(
            device->vk_device, &info);
    if (vr != VK_SUCCESS)
        return hresult_from_vk_result(vr);

    pthread_mutex_lock(&device->mutex);
    allocation->wici_resource_id = info.resource_id;
    allocation->wici_paging_state = VKD3D_WICI_PAGING_RESIDENT;
    allocation->wici_registered = true;
    allocation->wici_next = device->wici_residency.buffer_allocations;
    device->wici_residency.buffer_allocations = allocation;
    pthread_mutex_unlock(&device->mutex);

    vkd3d_wici_notify_buffer_paging(device, allocation,
            WICI_RESIDENCY_PAGE_IN,
            (int64_t)allocation->wici_bind_size, 0);
    TRACE("WiCi registered runtime-pageable buffer allocation "
            "%"PRIu64", bytes=%"PRIu64".\n",
            allocation->wici_resource_id,
            (uint64_t)allocation->wici_bind_size);
    return S_OK;
}

void vkd3d_wici_untrack_buffer_allocation(
        struct d3d12_device *device,
        struct vkd3d_memory_allocation *allocation)
{
    struct vkd3d_memory_allocation **link;
    uint64_t resource_id;
    bool registered;

    pthread_mutex_lock(&device->mutex);
    for (link = &device->wici_residency.buffer_allocations; *link;
            link = &(*link)->wici_next)
    {
        if (*link == allocation)
        {
            *link = allocation->wici_next;
            break;
        }
    }
    allocation->wici_next = NULL;
    resource_id = allocation->wici_resource_id;
    registered = allocation->wici_registered;
    allocation->wici_registered = false;
    pthread_mutex_unlock(&device->mutex);

    while (vkd3d_atomic_uint32_load_explicit(
            &allocation->wici_inflight_count,
            vkd3d_memory_order_acquire))
        sched_yield();

    if (registered && device->wici_residency.enabled)
        device->wici_residency.unregister_resource(
                device->vk_device, resource_id);
}

void vkd3d_wici_pin_buffer_allocation(
        struct d3d12_device *device,
        struct vkd3d_memory_allocation *allocation)
{
    struct vkd3d_memory_allocation *tracked = NULL;
    struct vkd3d_memory_allocation **link;
    uint64_t resource_id;

    if (!allocation || !allocation->wici_registered)
        return;

    resource_id = allocation->wici_resource_id;
    pthread_mutex_lock(&device->mutex);
    for (link = &device->wici_residency.buffer_allocations; *link;
            link = &(*link)->wici_next)
    {
        if (*link == allocation ||
                (*link)->wici_resource_id == resource_id)
        {
            tracked = *link;
            break;
        }
    }
    if (!tracked || tracked->wici_paging_state !=
            VKD3D_WICI_PAGING_RESIDENT)
    {
        pthread_mutex_unlock(&device->mutex);
        WARN("WiCi could not pin buffer allocation %"PRIu64
                " before acceleration-structure use.\n", resource_id);
        return;
    }

    *link = tracked->wici_next;
    tracked->wici_next = NULL;
    tracked->wici_registered = false;
    allocation->wici_registered = false;
    pthread_mutex_unlock(&device->mutex);

    while (vkd3d_atomic_uint32_load_explicit(
            &tracked->wici_inflight_count,
            vkd3d_memory_order_acquire))
        sched_yield();

    if (device->wici_residency.enabled)
        device->wici_residency.unregister_resource(
                device->vk_device, resource_id);
    INFO("WiCi pinned buffer allocation %"PRIu64
            " because it backs an acceleration structure.\n", resource_id);
}

void vkd3d_wici_cleanup_buffer_allocation(
        struct d3d12_device *device,
        struct vkd3d_memory_allocation *allocation)
{
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;

    if (allocation->wici_shadow_buffer && !allocation->wici_shadow_pooled)
        VK_CALL(vkDestroyBuffer(device->vk_device,
                allocation->wici_shadow_buffer, NULL));
    if (allocation->wici_shadow_memory.vk_memory &&
            !allocation->wici_shadow_pooled)
        vkd3d_free_device_memory(device,
                &allocation->wici_shadow_memory);
    vkd3d_free(allocation->wici_shadow_data);
    allocation->wici_shadow_buffer = VK_NULL_HANDLE;
    memset(&allocation->wici_shadow_memory, 0,
            sizeof(allocation->wici_shadow_memory));
    allocation->wici_shadow_data = NULL;
    allocation->wici_shadow_accounted = false;
    allocation->wici_shadow_offset = 0;
    allocation->wici_shadow_pooled = false;
    if (allocation->wici_backing_pooled)
    {
        if (device->wici_residency.paging_backing_resource_count)
            device->wici_residency.paging_backing_resource_count--;
        memset(&allocation->device_allocation, 0,
                sizeof(allocation->device_allocation));
        allocation->wici_backing_offset = 0;
        allocation->wici_backing_pooled = false;
    }
}

static struct d3d12_resource *vkd3d_wici_acquire_resource(
        struct d3d12_device *device, uint64_t resource_id)
{
    struct d3d12_resource *resource;

    pthread_mutex_lock(&device->mutex);
    for (resource = device->wici_residency.resources;
            resource; resource = resource->wici_next)
    {
        if (resource->wici_resource_id != resource_id)
            continue;
        if (!vkd3d_atomic_uint32_load_explicit(
                &resource->internal_refcount, vkd3d_memory_order_relaxed))
            resource = NULL;
        else
            d3d12_resource_incref(resource);
        break;
    }
    pthread_mutex_unlock(&device->mutex);
    return resource;
}

struct d3d12_resource *vkd3d_wici_acquire_resource_by_id(
        struct d3d12_device *device, uint64_t resource_id)
{
    return vkd3d_wici_acquire_resource(device, resource_id);
}

void vkd3d_wici_track_resource(struct d3d12_resource *resource)
{
    struct d3d12_device *device = resource->device;

    if (!device->wici_residency.enabled || !resource->wici_registered)
        return;
    pthread_mutex_lock(&device->mutex);
    resource->wici_next = device->wici_residency.resources;
    device->wici_residency.resources = resource;
    pthread_mutex_unlock(&device->mutex);
}

void vkd3d_wici_untrack_resource(struct d3d12_resource *resource)
{
    struct d3d12_device *device = resource->device;
    struct d3d12_resource **link;
    bool registered;
    uint64_t resource_id;

    pthread_mutex_lock(&device->mutex);
    for (link = &device->wici_residency.resources; *link;
            link = &(*link)->wici_next)
    {
        if (*link == resource)
        {
            *link = resource->wici_next;
            break;
        }
    }
    resource->wici_next = NULL;
    registered = resource->wici_registered;
    resource_id = resource->wici_resource_id;
    resource->wici_registered = false;
    pthread_mutex_unlock(&device->mutex);

    if (registered && device->wici_residency.enabled)
        device->wici_residency.unregister_resource(
                device->vk_device, resource_id);
}

static HRESULT vkd3d_wici_prepare_shadow_layout(
        struct d3d12_resource *resource)
{
    struct d3d12_device *device = resource->device;
    VkPhysicalDeviceLimits *limits =
            &device->device_info.properties2.properties.limits;
    VkDeviceSize offset_alignment =
            max((VkDeviceSize)4, limits->optimalBufferCopyOffsetAlignment);
    struct vkd3d_format_footprint footprint;
    VkImageSubresource subresource;
    VkImageSubresourceLayers layers;
    VkExtent3D extent;
    VkDeviceSize offset = 0;
    unsigned int i;

    if (resource->wici_shadow_regions)
        return S_OK;

    resource->wici_shadow_region_count =
            d3d12_resource_get_sub_resource_count(resource);
    if (!(resource->wici_shadow_regions = vkd3d_calloc(
            resource->wici_shadow_region_count,
            sizeof(*resource->wici_shadow_regions))))
        return E_OUTOFMEMORY;

    footprint = vkd3d_format_footprint_for_plane(resource->format, 0);
    for (i = 0; i < resource->wici_shadow_region_count; i++)
    {
        VkBufferImageCopy2 *region = &resource->wici_shadow_regions[i];
        VkDeviceSize blocks_w, blocks_h, bytes;

        subresource = d3d12_resource_get_vk_subresource(
                resource, i, false);
        layers = vk_subresource_layers_from_subresource(&subresource);
        extent = d3d12_resource_desc_get_vk_subresource_extent(
                &resource->desc, resource->format, &layers);
        blocks_w = (extent.width + footprint.block_width - 1) /
                footprint.block_width;
        blocks_h = (extent.height + footprint.block_height - 1) /
                footprint.block_height;
        bytes = blocks_w * blocks_h * extent.depth *
                footprint.block_byte_count;
        offset = align(offset, offset_alignment);

        memset(region, 0, sizeof(*region));
        region->sType = VK_STRUCTURE_TYPE_BUFFER_IMAGE_COPY_2;
        region->bufferOffset = offset;
        region->imageSubresource = layers;
        region->imageExtent = extent;
        offset += bytes;
    }
    resource->wici_shadow_size = align(offset, (VkDeviceSize)4096);
    return S_OK;
}

static HRESULT vkd3d_wici_create_shadow(struct d3d12_resource *resource)
{
    struct d3d12_device *device = resource->device;
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;
    HRESULT hr;

    if (resource->wici_shadow_buffer)
        return S_OK;
    if (FAILED(hr = vkd3d_wici_prepare_shadow_layout(resource)))
        return hr;

    if (FAILED(hr = vkd3d_create_buffer_explicit_usage(device,
            VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT_KHR |
            VK_BUFFER_USAGE_2_TRANSFER_DST_BIT_KHR,
            resource->wici_shadow_size, "WiCi texture RAM shadow",
            &resource->wici_shadow_buffer)))
        goto fail;
    if (FAILED(hr = vkd3d_allocate_internal_buffer_memory(device,
            resource->wici_shadow_buffer,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0,
            &resource->wici_shadow_memory)))
        goto fail;

    INFO("WiCi created RAM shadow for resource %"PRIu64
            ", shadow_bytes=%"PRIu64".\n",
            resource->wici_resource_id,
            (uint64_t)resource->wici_shadow_size);
    return S_OK;

fail:
    if (resource->wici_shadow_buffer && !resource->wici_shadow_pooled)
        VK_CALL(vkDestroyBuffer(device->vk_device,
                resource->wici_shadow_buffer, NULL));
    if (resource->wici_shadow_memory.vk_memory &&
            !resource->wici_shadow_pooled)
        vkd3d_free_device_memory(
                device, &resource->wici_shadow_memory);
    vkd3d_free(resource->wici_shadow_regions);
    resource->wici_shadow_buffer = VK_NULL_HANDLE;
    memset(&resource->wici_shadow_memory, 0,
            sizeof(resource->wici_shadow_memory));
    resource->wici_shadow_regions = NULL;
    resource->wici_shadow_offset = 0;
    resource->wici_shadow_pooled = false;
    resource->wici_shadow_region_count = 0;
    resource->wici_shadow_size = 0;
    resource->wici_shadow_offset = 0;
    resource->wici_shadow_pooled = false;
    return hr;
}

static void vkd3d_wici_record_shadow_copy(VkCommandBuffer command_buffer,
        struct d3d12_resource *resource, bool restore)
{
    struct d3d12_device *device = resource->device;
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;
    VkImageSubresourceRange image_range;
    VkImageMemoryBarrier2 image_barrier;
    VkBufferMemoryBarrier2 buffer_barrier;
    VkDependencyInfo dependency_info;

    image_range.aspectMask = resource->format->vk_aspect_mask;
    image_range.baseMipLevel = 0;
    image_range.levelCount = VK_REMAINING_MIP_LEVELS;
    image_range.baseArrayLayer = 0;
    image_range.layerCount = VK_REMAINING_ARRAY_LAYERS;

    memset(&image_barrier, 0, sizeof(image_barrier));
    image_barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    image_barrier.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
    image_barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    image_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    image_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    image_barrier.image = resource->res.vk_image;
    image_barrier.subresourceRange = image_range;

    memset(&buffer_barrier, 0, sizeof(buffer_barrier));
    buffer_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2;
    buffer_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    buffer_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    buffer_barrier.buffer = resource->wici_shadow_buffer;
    buffer_barrier.offset = resource->wici_shadow_offset;
    buffer_barrier.size = resource->wici_shadow_size;

    if (restore)
    {
        image_barrier.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
        image_barrier.srcAccessMask = 0;
        image_barrier.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        image_barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        buffer_barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        buffer_barrier.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
        buffer_barrier.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        buffer_barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    }
    else
    {
        image_barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        image_barrier.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
        image_barrier.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        image_barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
        buffer_barrier.srcStageMask = VK_PIPELINE_STAGE_2_NONE;
        buffer_barrier.srcAccessMask = 0;
        buffer_barrier.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
        buffer_barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    }

    memset(&dependency_info, 0, sizeof(dependency_info));
    dependency_info.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dependency_info.imageMemoryBarrierCount = 1;
    dependency_info.pImageMemoryBarriers = &image_barrier;
    dependency_info.bufferMemoryBarrierCount = 1;
    dependency_info.pBufferMemoryBarriers = &buffer_barrier;
    VK_CALL(vkCmdPipelineBarrier2(command_buffer, &dependency_info));

    if (restore)
    {
        VkCopyBufferToImageInfo2 copy_info;
        memset(&copy_info, 0, sizeof(copy_info));
        copy_info.sType = VK_STRUCTURE_TYPE_COPY_BUFFER_TO_IMAGE_INFO_2;
        copy_info.srcBuffer = resource->wici_shadow_buffer;
        copy_info.dstImage = resource->res.vk_image;
        copy_info.dstImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        copy_info.regionCount = resource->wici_shadow_region_count;
        copy_info.pRegions = resource->wici_shadow_regions;
        VK_CALL(vkCmdCopyBufferToImage2(command_buffer, &copy_info));
    }
    else
    {
        VkCopyImageToBufferInfo2 copy_info;
        memset(&copy_info, 0, sizeof(copy_info));
        copy_info.sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_BUFFER_INFO_2;
        copy_info.srcImage = resource->res.vk_image;
        copy_info.srcImageLayout = VK_IMAGE_LAYOUT_GENERAL;
        copy_info.dstBuffer = resource->wici_shadow_buffer;
        copy_info.regionCount = resource->wici_shadow_region_count;
        copy_info.pRegions = resource->wici_shadow_regions;
        VK_CALL(vkCmdCopyImageToBuffer2(command_buffer, &copy_info));
    }

    image_barrier.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    image_barrier.srcAccessMask = restore
            ? VK_ACCESS_2_TRANSFER_WRITE_BIT
            : VK_ACCESS_2_TRANSFER_READ_BIT;
    image_barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    image_barrier.dstAccessMask =
            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    buffer_barrier.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    buffer_barrier.srcAccessMask = restore
            ? VK_ACCESS_2_TRANSFER_READ_BIT
            : VK_ACCESS_2_TRANSFER_WRITE_BIT;
    buffer_barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    buffer_barrier.dstAccessMask =
            VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    VK_CALL(vkCmdPipelineBarrier2(command_buffer, &dependency_info));
}

static HRESULT vkd3d_wici_copy_shadow(
        struct d3d12_resource *resource, bool restore)
{
    struct d3d12_device *device = resource->device;
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;
    struct vkd3d_queue *queue = device->memory_transfers.vkd3d_queue;
    VkCommandBufferAllocateInfo allocate_info;
    VkCommandPoolCreateInfo pool_info;
    VkCommandBufferBeginInfo begin_info;
    VkCommandBufferSubmitInfo command_info;
    VkSubmitInfo2 submit_info;
    VkCommandPool command_pool = VK_NULL_HANDLE;
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    VkResult vr;

    memset(&pool_info, 0, sizeof(pool_info));
    pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    pool_info.queueFamilyIndex = queue->vk_family_index;
    if ((vr = VK_CALL(vkCreateCommandPool(
            device->vk_device, &pool_info, NULL, &command_pool))) < 0)
        return hresult_from_vk_result(vr);

    memset(&allocate_info, 0, sizeof(allocate_info));
    allocate_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocate_info.commandPool = command_pool;
    allocate_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocate_info.commandBufferCount = 1;
    if ((vr = VK_CALL(vkAllocateCommandBuffers(
            device->vk_device, &allocate_info, &command_buffer))) < 0)
        goto done;

    memset(&begin_info, 0, sizeof(begin_info));
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if ((vr = VK_CALL(vkBeginCommandBuffer(
            command_buffer, &begin_info))) < 0)
        goto done;

    vkd3d_wici_record_shadow_copy(command_buffer, resource, restore);

    if ((vr = VK_CALL(vkEndCommandBuffer(command_buffer))) < 0)
        goto done;

    memset(&command_info, 0, sizeof(command_info));
    command_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    command_info.commandBuffer = command_buffer;
    memset(&submit_info, 0, sizeof(submit_info));
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    submit_info.commandBufferInfoCount = 1;
    submit_info.pCommandBufferInfos = &command_info;
    if ((vr = VK_CALL(vkQueueSubmit2(
            queue->vk_queue, 1, &submit_info, VK_NULL_HANDLE))) < 0)
        goto done;
    vr = VK_CALL(vkQueueWaitIdle(queue->vk_queue));

done:
    if (command_pool)
        VK_CALL(vkDestroyCommandPool(
                device->vk_device, command_pool, NULL));
    return hresult_from_vk_result(vr);
}

HRESULT vkd3d_wici_bind_sparse_resource(
        struct d3d12_resource *resource, VkDeviceMemory memory)
{
    struct d3d12_device *device = resource->device;
    struct vkd3d_queue *vkd3d_queue = device->internal_sparse_queue;
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;
    struct d3d12_sparse_info *sparse = &resource->sparse;
    VkSparseImageOpaqueMemoryBindInfo opaque_info;
    VkSparseImageMemoryBindInfo image_info;
    VkSparseImageMemoryBind *image_binds = NULL;
    VkSparseMemoryBind *opaque_binds = NULL;
    VkTimelineSemaphoreSubmitInfo timeline_info;
    VkBindSparseInfo bind_info;
    uint64_t signal_value;
    unsigned int standard_count;
    VkQueue vk_queue;
    bool acquired_queue = false;
    unsigned int i;
    VkResult vr;

    standard_count = sparse->packed_mips.NumPackedMips
            ? sparse->packed_mips.StartTileIndexInOverallResource
            : sparse->tile_count;
    if (standard_count && !(image_binds = vkd3d_calloc(
            standard_count, sizeof(*image_binds))))
        return E_OUTOFMEMORY;
    if (sparse->tile_count > standard_count &&
            !(opaque_binds = vkd3d_calloc(
            sparse->tile_count - standard_count, sizeof(*opaque_binds))))
    {
        vkd3d_free(image_binds);
        return E_OUTOFMEMORY;
    }

    for (i = 0; i < standard_count; i++)
    {
        image_binds[i].subresource = sparse->tiles[i].image.subresource;
        image_binds[i].offset = sparse->tiles[i].image.offset;
        image_binds[i].extent = sparse->tiles[i].image.extent;
        image_binds[i].memory = memory;
        image_binds[i].memoryOffset = resource->wici_backing_offset +
                (VkDeviceSize)i * VKD3D_TILE_SIZE;
    }
    for (i = standard_count; i < sparse->tile_count; i++)
    {
        unsigned int index = i - standard_count;
        opaque_binds[index].resourceOffset =
                sparse->tiles[i].buffer.offset;
        opaque_binds[index].size = sparse->tiles[i].buffer.length;
        opaque_binds[index].memory = memory;
        opaque_binds[index].memoryOffset = resource->wici_backing_offset +
                (VkDeviceSize)i * VKD3D_TILE_SIZE;
    }

    memset(&bind_info, 0, sizeof(bind_info));
    bind_info.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO;
    if (standard_count)
    {
        memset(&image_info, 0, sizeof(image_info));
        image_info.image = resource->res.vk_image;
        image_info.bindCount = standard_count;
        image_info.pBinds = image_binds;
        bind_info.imageBindCount = 1;
        bind_info.pImageBinds = &image_info;
    }
    if (sparse->tile_count > standard_count)
    {
        memset(&opaque_info, 0, sizeof(opaque_info));
        opaque_info.image = resource->res.vk_image;
        opaque_info.bindCount = sparse->tile_count - standard_count;
        opaque_info.pBinds = opaque_binds;
        bind_info.imageOpaqueBindCount = 1;
        bind_info.pImageOpaqueBinds = &opaque_info;
    }

    if (device->wici_residency.paging_phase_active)
        vk_queue = vkd3d_queue->vk_queue;
    else if (!(vk_queue = vkd3d_queue_acquire(vkd3d_queue)))
    {
        vkd3d_free(image_binds);
        vkd3d_free(opaque_binds);
        return E_FAIL;
    }
    else
        acquired_queue = true;

    /* Resource creation can enqueue thousands of initial sparse binds while
     * a game streams textures. Serial QueueWaitIdle here turns every image
     * into a GPU round trip. Chain creation binds on the device sparse-init
     * timeline and make normal queues wait for the resulting value instead.
     * Paging keeps the synchronous path because backing is freed/reused as
     * soon as EVICT/RESTORE returns. */
    signal_value = 0;
    if (!device->wici_residency.paging_phase_active)
    {
        signal_value = device->sparse_init_timeline_value + 1;
        memset(&timeline_info, 0, sizeof(timeline_info));
        timeline_info.sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO;
        timeline_info.waitSemaphoreValueCount = 1;
        timeline_info.pWaitSemaphoreValues = &device->sparse_init_timeline_value;
        timeline_info.signalSemaphoreValueCount = 1;
        timeline_info.pSignalSemaphoreValues = &signal_value;
        bind_info.pNext = &timeline_info;
        bind_info.waitSemaphoreCount = 1;
        bind_info.pWaitSemaphores = &device->sparse_init_timeline;
        bind_info.signalSemaphoreCount = 1;
        bind_info.pSignalSemaphores = &device->sparse_init_timeline;
    }
    vr = VK_CALL(vkQueueBindSparse(
            vk_queue, 1, &bind_info, VK_NULL_HANDLE));
    if (vr == VK_SUCCESS && device->wici_residency.paging_phase_active &&
            !device->wici_residency.paging_batch_bind_active)
        vr = VK_CALL(vkQueueWaitIdle(vk_queue));
    else if (vr == VK_SUCCESS)
    {
        device->sparse_init_timeline_value = signal_value;
        sparse->init_timeline_value = signal_value;
        /* vkd3d_add_wait_to_all_queues() can touch the internal sparse
         * queue too. Release its submission lock first, matching the native
         * sparse resource initialization path. */
        if (acquired_queue)
        {
            vkd3d_queue_release(vkd3d_queue);
            acquired_queue = false;
        }
        vkd3d_add_wait_to_all_queues(device,
                device->sparse_init_timeline, signal_value);
    }
    if (acquired_queue)
        vkd3d_queue_release(vkd3d_queue);
    if (vr == VK_SUCCESS)
    {
        for (i = 0; i < sparse->tile_count; i++)
        {
            sparse->tiles[i].vk_memory = memory;
            sparse->tiles[i].vk_offset = resource->wici_backing_offset +
                    (VkDeviceSize)i * VKD3D_TILE_SIZE;
        }
    }

    vkd3d_free(image_binds);
    vkd3d_free(opaque_binds);
    return hresult_from_vk_result(vr);
}

static HRESULT vkd3d_wici_create_buffer_migration_target(
        struct d3d12_device *device,
        struct vkd3d_memory_allocation *allocation,
        bool host_visible, VkBuffer *buffer,
        struct vkd3d_device_memory_allocation *memory)
{
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;
    const VkPhysicalDeviceMemoryProperties *memory_properties =
            &device->memory_properties;
    VkMemoryAllocateFlagsInfo flags_info;
    VkMemoryRequirements requirements;
    VkBindBufferMemoryInfo bind_info;
    VkMemoryPropertyFlags required_flags;
    uint32_t type_mask;
    uint32_t i;
    VkResult vr;
    HRESULT hr;

    *buffer = VK_NULL_HANDLE;
    memset(memory, 0, sizeof(*memory));
    if (FAILED(hr = vkd3d_create_buffer_explicit_usage(device,
            VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT_KHR |
            VK_BUFFER_USAGE_2_TRANSFER_DST_BIT_KHR |
            (host_visible ? 0 :
                    VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT_KHR),
            allocation->wici_bind_size,
            host_visible ? "WiCi host buffer migration target" :
                    "WiCi VRAM buffer migration target",
            buffer)))
        return hr;

    VK_CALL(vkGetBufferMemoryRequirements(
            device->vk_device, *buffer, &requirements));
    type_mask = requirements.memoryTypeBits;
    /* The host buffer is an independent checkpoint copy. During EVICT the
     * original sparse buffer is unbound, so RAM does not need to be a legal
     * sparse backing type for that GPU VA. RESTORE binds fresh device-local
     * memory at the original object/VA before copying this shadow back. */
    if (!host_visible)
        type_mask &= allocation->wici_memory_type_bits;
    required_flags = host_visible
            ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    for (i = 0; i < memory_properties->memoryTypeCount; i++)
    {
        VkMemoryPropertyFlags properties =
                memory_properties->memoryTypes[i].propertyFlags;
        if (!(type_mask & (1u << i)))
            continue;
        if ((properties & required_flags) != required_flags ||
                (host_visible &&
                (properties & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)))
            type_mask &= ~(1u << i);
    }
    if (!type_mask)
    {
        WARN("WiCi found no %s memory type compatible with sparse "
                "buffer allocation %"PRIu64".\n",
                host_visible ? "host-visible non-device-local" :
                        "device-local",
                allocation->wici_resource_id);
        hr = E_OUTOFMEMORY;
        goto fail;
    }

    memset(&flags_info, 0, sizeof(flags_info));
    flags_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    flags_info.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    if (FAILED(hr = vkd3d_allocate_device_memory(device,
            max(requirements.size, allocation->wici_bind_size),
            required_flags, type_mask,
            &flags_info, false, memory)))
        goto fail;

    memset(&bind_info, 0, sizeof(bind_info));
    bind_info.sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO;
    bind_info.buffer = *buffer;
    bind_info.memory = memory->vk_memory;
    if ((vr = VK_CALL(vkBindBufferMemory2(
            device->vk_device, 1, &bind_info))) < 0)
    {
        hr = hresult_from_vk_result(vr);
        goto fail;
    }
    return S_OK;

fail:
    if (memory->vk_memory)
        vkd3d_free_device_memory(device, memory);
    if (*buffer)
        VK_CALL(vkDestroyBuffer(device->vk_device, *buffer, NULL));
    *buffer = VK_NULL_HANDLE;
    memset(memory, 0, sizeof(*memory));
    return hr;
}

static void vkd3d_wici_record_buffer_copy(struct d3d12_device *device,
        VkCommandBuffer command_buffer, VkBuffer source,
        VkDeviceSize source_offset, VkBuffer destination,
        VkDeviceSize destination_offset, VkDeviceSize size)
{
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;
    VkCopyBufferInfo2 copy_info;
    VkBufferCopy2 region;
    VkMemoryBarrier2 barrier;
    VkDependencyInfo dependency_info;

    memset(&region, 0, sizeof(region));
    region.sType = VK_STRUCTURE_TYPE_BUFFER_COPY_2;
    region.srcOffset = source_offset;
    region.dstOffset = destination_offset;
    region.size = size;
    memset(&copy_info, 0, sizeof(copy_info));
    copy_info.sType = VK_STRUCTURE_TYPE_COPY_BUFFER_INFO_2;
    copy_info.srcBuffer = source;
    copy_info.dstBuffer = destination;
    copy_info.regionCount = 1;
    copy_info.pRegions = &region;

    memset(&barrier, 0, sizeof(barrier));
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT |
            VK_ACCESS_2_TRANSFER_WRITE_BIT;
    memset(&dependency_info, 0, sizeof(dependency_info));
    dependency_info.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dependency_info.memoryBarrierCount = 1;
    dependency_info.pMemoryBarriers = &barrier;
    VK_CALL(vkCmdPipelineBarrier2(command_buffer, &dependency_info));
    VK_CALL(vkCmdCopyBuffer2(command_buffer, &copy_info));

    barrier.srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT;
    barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT |
            VK_ACCESS_2_MEMORY_WRITE_BIT;
    VK_CALL(vkCmdPipelineBarrier2(command_buffer, &dependency_info));
}

static HRESULT vkd3d_wici_copy_buffer_allocation(
        struct d3d12_device *device,
        VkBuffer source, VkBuffer destination, VkDeviceSize size)
{
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;
    struct vkd3d_queue *queue = device->memory_transfers.vkd3d_queue;
    VkCommandBufferAllocateInfo allocate_info;
    VkCommandPoolCreateInfo pool_info;
    VkCommandBufferBeginInfo begin_info;
    VkCommandBufferSubmitInfo command_info;
    VkSubmitInfo2 submit_info;
    VkCommandPool command_pool = VK_NULL_HANDLE;
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    VkResult vr;

    memset(&pool_info, 0, sizeof(pool_info));
    pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    pool_info.queueFamilyIndex = queue->vk_family_index;
    if ((vr = VK_CALL(vkCreateCommandPool(device->vk_device,
            &pool_info, NULL, &command_pool))) < 0)
        return hresult_from_vk_result(vr);

    memset(&allocate_info, 0, sizeof(allocate_info));
    allocate_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocate_info.commandPool = command_pool;
    allocate_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocate_info.commandBufferCount = 1;
    if ((vr = VK_CALL(vkAllocateCommandBuffers(device->vk_device,
            &allocate_info, &command_buffer))) < 0)
        goto done;

    memset(&begin_info, 0, sizeof(begin_info));
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if ((vr = VK_CALL(vkBeginCommandBuffer(
            command_buffer, &begin_info))) < 0)
        goto done;

    vkd3d_wici_record_buffer_copy(device, command_buffer,
            source, 0, destination, 0, size);
    if ((vr = VK_CALL(vkEndCommandBuffer(command_buffer))) < 0)
        goto done;

    memset(&command_info, 0, sizeof(command_info));
    command_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    command_info.commandBuffer = command_buffer;
    memset(&submit_info, 0, sizeof(submit_info));
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    submit_info.commandBufferInfoCount = 1;
    submit_info.pCommandBufferInfos = &command_info;
    if ((vr = VK_CALL(vkQueueSubmit2(queue->vk_queue,
            1, &submit_info, VK_NULL_HANDLE))) < 0)
        goto done;
    vr = VK_CALL(vkQueueWaitIdle(queue->vk_queue));

done:
    if (command_pool)
        VK_CALL(vkDestroyCommandPool(
                device->vk_device, command_pool, NULL));
    return hresult_from_vk_result(vr);
}

static int vkd3d_wici_rtas_op_priority(const struct vkd3d_wici_rtas_op *op)
{
    return op->build_info.type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR
            ? 2 : 0;
}

static int vkd3d_wici_rtas_op_compare(const void *a, const void *b)
{
    const struct vkd3d_wici_rtas_op *left =
            *(const struct vkd3d_wici_rtas_op * const *)a;
    const struct vkd3d_wici_rtas_op *right =
            *(const struct vkd3d_wici_rtas_op * const *)b;
    int left_priority = vkd3d_wici_rtas_op_priority(left);
    int right_priority = vkd3d_wici_rtas_op_priority(right);

    if (left_priority != right_priority)
        return left_priority < right_priority ? -1 : 1;
    if (left->serial == right->serial)
        return 0;
    return left->serial < right->serial ? -1 : 1;
}

static bool vkd3d_wici_rtas_resource_pending(
        struct d3d12_device *device, uint64_t resource_id)
{
    struct vkd3d_memory_allocation *allocation;

    for (allocation = device->wici_residency.buffer_allocations;
            allocation; allocation = allocation->wici_next)
        if (allocation->wici_resource_id == resource_id)
            return allocation->wici_rtas_rebuild_pending;
    return false;
}

struct vkd3d_wici_temp_rtas
{
    VkBuffer buffer;
    struct vkd3d_device_memory_allocation memory;
    VkAccelerationStructureKHR acceleration_structure;
};

static void vkd3d_wici_destroy_temp_rtas(struct d3d12_device *device,
        struct vkd3d_wici_temp_rtas *temp)
{
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;

    if (temp->acceleration_structure)
        VK_CALL(vkDestroyAccelerationStructureKHR(device->vk_device,
                temp->acceleration_structure, NULL));
    if (temp->buffer)
        VK_CALL(vkDestroyBuffer(device->vk_device, temp->buffer, NULL));
    if (temp->memory.vk_memory)
        vkd3d_free_device_memory(device, &temp->memory);
    memset(temp, 0, sizeof(*temp));
}

static HRESULT vkd3d_wici_create_temp_rtas(struct d3d12_device *device,
        VkDeviceSize size, VkAccelerationStructureTypeKHR type,
        struct vkd3d_wici_temp_rtas *temp)
{
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;
    VkAccelerationStructureCreateInfoKHR as_info;
    VkBindBufferMemoryInfo bind_info;
    VkMemoryAllocateFlagsInfo allocate_flags;
    VkMemoryRequirements requirements;
    VkBufferCreateInfo buffer_info;
    VkResult vr;
    HRESULT hr;

    memset(temp, 0, sizeof(*temp));
    if (!size)
        return S_OK;
    memset(&buffer_info, 0, sizeof(buffer_info));
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = size;
    buffer_info.usage = VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if ((vr = VK_CALL(vkCreateBuffer(device->vk_device, &buffer_info,
            NULL, &temp->buffer))) < 0)
        return hresult_from_vk_result(vr);
    VK_CALL(vkGetBufferMemoryRequirements(device->vk_device,
            temp->buffer, &requirements));
    memset(&allocate_flags, 0, sizeof(allocate_flags));
    allocate_flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    allocate_flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    if (FAILED(hr = vkd3d_allocate_device_memory(device,
            requirements.size, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            requirements.memoryTypeBits, &allocate_flags, false,
            &temp->memory)))
        goto fail;
    memset(&bind_info, 0, sizeof(bind_info));
    bind_info.sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO;
    bind_info.buffer = temp->buffer;
    bind_info.memory = temp->memory.vk_memory;
    if ((vr = VK_CALL(vkBindBufferMemory2(device->vk_device,
            1, &bind_info))) < 0)
    {
        hr = hresult_from_vk_result(vr);
        goto fail;
    }
    memset(&as_info, 0, sizeof(as_info));
    as_info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    as_info.buffer = temp->buffer;
    as_info.size = size;
    as_info.type = type;
    if ((vr = VK_CALL(vkCreateAccelerationStructureKHR(device->vk_device,
            &as_info, NULL, &temp->acceleration_structure))) < 0)
    {
        hr = hresult_from_vk_result(vr);
        goto fail;
    }
    return S_OK;

fail:
    vkd3d_wici_destroy_temp_rtas(device, temp);
    return hr;
}

struct vkd3d_wici_host_bda_buffer
{
    VkBuffer buffer;
    struct vkd3d_device_memory_allocation memory;
    VkDeviceAddress va;
    void *map;
};

static void vkd3d_wici_destroy_host_bda_buffer(
        struct d3d12_device *device,
        struct vkd3d_wici_host_bda_buffer *buffer)
{
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;

    if (buffer->map)
        VK_CALL(vkUnmapMemory(device->vk_device, buffer->memory.vk_memory));
    if (buffer->buffer)
        VK_CALL(vkDestroyBuffer(device->vk_device, buffer->buffer, NULL));
    if (buffer->memory.vk_memory)
        vkd3d_free_device_memory(device, &buffer->memory);
    memset(buffer, 0, sizeof(*buffer));
}

static HRESULT vkd3d_wici_create_host_bda_buffer(
        struct d3d12_device *device, VkDeviceSize size,
        struct vkd3d_wici_host_bda_buffer *buffer)
{
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;
    VkMemoryAllocateFlagsInfo allocate_flags;
    VkBufferDeviceAddressInfo address_info;
    VkBindBufferMemoryInfo bind_info;
    VkMemoryRequirements requirements;
    VkBufferCreateInfo buffer_info;
    VkResult vr;
    HRESULT hr;

    memset(buffer, 0, sizeof(*buffer));
    memset(&buffer_info, 0, sizeof(buffer_info));
    buffer_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buffer_info.size = size;
    buffer_info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    buffer_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if ((vr = VK_CALL(vkCreateBuffer(device->vk_device, &buffer_info,
            NULL, &buffer->buffer))) < 0)
        return hresult_from_vk_result(vr);
    VK_CALL(vkGetBufferMemoryRequirements(device->vk_device,
            buffer->buffer, &requirements));
    memset(&allocate_flags, 0, sizeof(allocate_flags));
    allocate_flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    allocate_flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    if (FAILED(hr = vkd3d_allocate_device_memory(device,
            requirements.size, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            requirements.memoryTypeBits, &allocate_flags, false,
            &buffer->memory)))
        goto fail;
    memset(&bind_info, 0, sizeof(bind_info));
    bind_info.sType = VK_STRUCTURE_TYPE_BIND_BUFFER_MEMORY_INFO;
    bind_info.buffer = buffer->buffer;
    bind_info.memory = buffer->memory.vk_memory;
    if ((vr = VK_CALL(vkBindBufferMemory2(device->vk_device,
            1, &bind_info))) < 0)
    {
        hr = hresult_from_vk_result(vr);
        goto fail;
    }
    if ((vr = VK_CALL(vkMapMemory(device->vk_device,
            buffer->memory.vk_memory, 0, size, 0, &buffer->map))) < 0)
    {
        hr = hresult_from_vk_result(vr);
        goto fail;
    }
    memset(&address_info, 0, sizeof(address_info));
    address_info.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    address_info.buffer = buffer->buffer;
    buffer->va = VK_CALL(vkGetBufferDeviceAddress(device->vk_device,
            &address_info));
    if (!buffer->va)
    {
        hr = E_FAIL;
        goto fail;
    }
    return S_OK;

fail:
    vkd3d_wici_destroy_host_bda_buffer(device, buffer);
    return hr;
}

static VkResult vkd3d_wici_submit_one_time(struct d3d12_device *device,
        struct vkd3d_queue *queue, VkCommandBuffer command_buffer)
{
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;
    VkCommandBufferSubmitInfo command_info;
    VkSubmitInfo2 submit_info;
    VkResult vr;

    if ((vr = VK_CALL(vkEndCommandBuffer(command_buffer))) < 0)
        return vr;
    memset(&command_info, 0, sizeof(command_info));
    command_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    command_info.commandBuffer = command_buffer;
    memset(&submit_info, 0, sizeof(submit_info));
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    submit_info.commandBufferInfoCount = 1;
    submit_info.pCommandBufferInfos = &command_info;
    if ((vr = VK_CALL(vkQueueSubmit2(queue->vk_queue,
            1, &submit_info, VK_NULL_HANDLE))) < 0)
        return vr;
    return VK_CALL(vkQueueWaitIdle(queue->vk_queue));
}

static VkResult vkd3d_wici_begin_one_time(struct d3d12_device *device,
        struct vkd3d_queue *queue, VkCommandPool *pool,
        VkCommandBuffer *command_buffer)
{
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;
    VkCommandBufferAllocateInfo allocate_info;
    VkCommandPoolCreateInfo pool_info;
    VkCommandBufferBeginInfo begin_info;
    VkResult vr;

    memset(&pool_info, 0, sizeof(pool_info));
    pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    pool_info.queueFamilyIndex = queue->vk_family_index;
    if ((vr = VK_CALL(vkCreateCommandPool(device->vk_device,
            &pool_info, NULL, pool))) < 0)
        return vr;
    memset(&allocate_info, 0, sizeof(allocate_info));
    allocate_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocate_info.commandPool = *pool;
    allocate_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocate_info.commandBufferCount = 1;
    if ((vr = VK_CALL(vkAllocateCommandBuffers(device->vk_device,
            &allocate_info, command_buffer))) < 0)
        return vr;
    memset(&begin_info, 0, sizeof(begin_info));
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    return VK_CALL(vkBeginCommandBuffer(*command_buffer, &begin_info));
}

static HRESULT vkd3d_wici_transfer_serialized_rtas(
        struct d3d12_device *device, uint64_t resource_id, bool restore)
{
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;
    struct vkd3d_queue *queue = device->memory_transfers.vkd3d_queue;
    struct vkd3d_wici_host_bda_buffer staging;
    struct vkd3d_wici_rtas_op **ops = NULL;
    VkAccelerationStructureKHR *handles = NULL;
    VkDeviceSize *sizes = NULL;
    VkDeviceSize *offsets = NULL;
    VkCommandPool command_pool = VK_NULL_HANDLE;
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    VkQueryPool query_pool = VK_NULL_HANDLE;
    VkQueryPoolCreateInfo query_info;
    VkMemoryBarrier2 barrier;
    VkDependencyInfo dependency_info;
    VkDeviceSize total_size = 0;
    size_t op_count = 0;
    size_t i;
    VkResult vr = VK_SUCCESS;
    HRESULT hr = S_OK;

    memset(&staging, 0, sizeof(staging));
    pthread_mutex_lock(&device->mutex);
    if (!(ops = vkd3d_calloc(device->wici_residency.rtas_op_count,
            sizeof(*ops))))
    {
        pthread_mutex_unlock(&device->mutex);
        return E_OUTOFMEMORY;
    }
    for (i = 0; i < device->wici_residency.rtas_op_count; i++)
    {
        struct vkd3d_wici_rtas_op *op =
                &device->wici_residency.rtas_ops[i];
        if (op->dst && ((!restore && op->resource_id == resource_id) ||
                (restore && op->serialized_data &&
                vkd3d_wici_rtas_resource_pending(device,
                op->resource_id))))
            ops[op_count++] = op;
    }
    pthread_mutex_unlock(&device->mutex);
    if (!op_count)
    {
        hr = E_FAIL;
        goto done;
    }
    qsort(ops, op_count, sizeof(*ops), vkd3d_wici_rtas_op_compare);
    if (!(sizes = vkd3d_calloc(op_count, sizeof(*sizes))) ||
            !(offsets = vkd3d_calloc(op_count, sizeof(*offsets))))
    {
        hr = E_OUTOFMEMORY;
        goto done;
    }

    if (!restore)
    {
        if (!(handles = vkd3d_calloc(op_count, sizeof(*handles))))
        {
            hr = E_OUTOFMEMORY;
            goto done;
        }
        memset(&query_info, 0, sizeof(query_info));
        query_info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        query_info.queryType =
                VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR;
        query_info.queryCount = op_count;
        if ((vr = VK_CALL(vkCreateQueryPool(device->vk_device,
                &query_info, NULL, &query_pool))) < 0)
            goto done;
        if ((vr = vkd3d_wici_begin_one_time(device, queue,
                &command_pool, &command_buffer)) < 0)
            goto done;
        for (i = 0; i < op_count; i++)
            handles[i] = ops[i]->dst;
        VK_CALL(vkCmdResetQueryPool(command_buffer, query_pool,
                0, op_count));
        VK_CALL(vkCmdWriteAccelerationStructuresPropertiesKHR(
                command_buffer, op_count, handles,
                VK_QUERY_TYPE_ACCELERATION_STRUCTURE_SERIALIZATION_SIZE_KHR,
                query_pool, 0));
        if ((vr = vkd3d_wici_submit_one_time(device, queue,
                command_buffer)) < 0)
            goto done;
        VK_CALL(vkDestroyCommandPool(device->vk_device,
                command_pool, NULL));
        command_pool = VK_NULL_HANDLE;
        command_buffer = VK_NULL_HANDLE;
        vr = VK_CALL(vkGetQueryPoolResults(device->vk_device, query_pool,
                0, op_count, op_count * sizeof(*sizes), sizes,
                sizeof(*sizes), VK_QUERY_RESULT_64_BIT |
                VK_QUERY_RESULT_WAIT_BIT));
        if (vr < 0)
            goto done;
        VK_CALL(vkDestroyQueryPool(device->vk_device, query_pool, NULL));
        query_pool = VK_NULL_HANDLE;
        for (i = 0; i < op_count; i++)
        {
            offsets[i] = total_size = align64(total_size, 256);
            total_size += sizes[i];
            vkd3d_free(ops[i]->serialized_data);
            ops[i]->serialized_data = vkd3d_malloc(sizes[i]);
            ops[i]->serialized_size = sizes[i];
            if (!ops[i]->serialized_data)
            {
                hr = E_OUTOFMEMORY;
                goto done;
            }
        }
    }
    else
    {
        for (i = 0; i < op_count; i++)
        {
            offsets[i] = total_size = align64(total_size, 256);
            sizes[i] = ops[i]->serialized_size;
            total_size += sizes[i];
        }
    }
    if (FAILED(hr = vkd3d_wici_create_host_bda_buffer(device,
            total_size, &staging)))
        goto done;
    if (restore)
        for (i = 0; i < op_count; i++)
            memcpy((uint8_t *)staging.map + offsets[i],
                    ops[i]->serialized_data, sizes[i]);
    if ((vr = vkd3d_wici_begin_one_time(device, queue,
            &command_pool, &command_buffer)) < 0)
        goto done;
    memset(&barrier, 0, sizeof(barrier));
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    barrier.srcStageMask =
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    barrier.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    barrier.dstStageMask =
            VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    barrier.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
            VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    memset(&dependency_info, 0, sizeof(dependency_info));
    dependency_info.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dependency_info.memoryBarrierCount = 1;
    dependency_info.pMemoryBarriers = &barrier;
    for (i = 0; i < op_count; i++)
    {
        if (!restore)
        {
            VkCopyAccelerationStructureToMemoryInfoKHR info;
            memset(&info, 0, sizeof(info));
            info.sType =
                    VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_TO_MEMORY_INFO_KHR;
            info.src = ops[i]->dst;
            info.dst.deviceAddress = staging.va + offsets[i];
            info.mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_SERIALIZE_KHR;
            VK_CALL(vkCmdCopyAccelerationStructureToMemoryKHR(
                    command_buffer, &info));
        }
        else
        {
            VkCopyMemoryToAccelerationStructureInfoKHR info;
            if (i && vkd3d_wici_rtas_op_priority(ops[i - 1]) !=
                    vkd3d_wici_rtas_op_priority(ops[i]))
                VK_CALL(vkCmdPipelineBarrier2(command_buffer,
                        &dependency_info));
            memset(&info, 0, sizeof(info));
            info.sType =
                    VK_STRUCTURE_TYPE_COPY_MEMORY_TO_ACCELERATION_STRUCTURE_INFO_KHR;
            info.src.deviceAddress = staging.va + offsets[i];
            info.dst = ops[i]->dst;
            info.mode = VK_COPY_ACCELERATION_STRUCTURE_MODE_DESERIALIZE_KHR;
            VK_CALL(vkCmdCopyMemoryToAccelerationStructureKHR(
                    command_buffer, &info));
        }
    }
    if ((vr = vkd3d_wici_submit_one_time(device, queue,
            command_buffer)) < 0)
        goto done;
    if (!restore)
    {
        for (i = 0; i < op_count; i++)
            memcpy(ops[i]->serialized_data,
                    (uint8_t *)staging.map + offsets[i], sizes[i]);
        pthread_mutex_lock(&device->mutex);
        {
            struct vkd3d_memory_allocation *allocation;
            for (allocation = device->wici_residency.buffer_allocations;
                    allocation; allocation = allocation->wici_next)
                if (allocation->wici_resource_id == resource_id)
                {
                    allocation->wici_rtas_serialized_size = total_size;
                    break;
                }
        }
        pthread_mutex_unlock(&device->mutex);
    }
    INFO("WiCi %s %zu RTAS objects, bytes=%"PRIu64".\n",
            restore ? "deserialized" : "serialized", op_count,
            (uint64_t)total_size);

done:
    if (command_pool)
        VK_CALL(vkDestroyCommandPool(device->vk_device,
                command_pool, NULL));
    if (query_pool)
        VK_CALL(vkDestroyQueryPool(device->vk_device, query_pool, NULL));
    vkd3d_wici_destroy_host_bda_buffer(device, &staging);
    vkd3d_free(handles);
    vkd3d_free(sizes);
    vkd3d_free(offsets);
    vkd3d_free(ops);
    return FAILED(hr) ? hr : hresult_from_vk_result(vr);
}

static HRESULT vkd3d_wici_rebuild_rtas(struct d3d12_device *device)
{
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;
    struct vkd3d_queue *queue = device->memory_transfers.vkd3d_queue;
    struct vkd3d_wici_rtas_op **ops = NULL;
    struct vkd3d_memory_allocation *allocation;
    VkCommandBufferAllocateInfo allocate_info;
    VkCommandPoolCreateInfo pool_info;
    VkCommandBufferBeginInfo begin_info;
    VkCommandBufferSubmitInfo command_info;
    VkMemoryBarrier2 barrier;
    VkDependencyInfo dependency_info;
    VkSubmitInfo2 submit_info;
    VkCommandPool command_pool = VK_NULL_HANDLE;
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    struct vkd3d_scratch_buffer scratch;
    struct vkd3d_wici_temp_rtas temp_blas;
    struct vkd3d_wici_temp_rtas temp_tlas;
    VkDeviceSize scratch_size = 0;
    VkDeviceSize temp_blas_size = 0;
    VkDeviceSize temp_tlas_size = 0;
    VkDeviceAddress scratch_va = 0;
    bool scratch_acquired = false;
    size_t op_count = 0;
    size_t pending_count = 0;
    size_t i;
    VkResult vr = VK_SUCCESS;
    HRESULT hr = S_OK;

    memset(&scratch, 0, sizeof(scratch));
    memset(&temp_blas, 0, sizeof(temp_blas));
    memset(&temp_tlas, 0, sizeof(temp_tlas));

    pthread_mutex_lock(&device->mutex);
    for (allocation = device->wici_residency.buffer_allocations;
            allocation; allocation = allocation->wici_next)
        if (allocation->wici_rtas_rebuild_pending)
            pending_count++;
    if (!pending_count)
    {
        pthread_mutex_unlock(&device->mutex);
        return S_OK;
    }
    pthread_mutex_unlock(&device->mutex);
    hr = vkd3d_wici_transfer_serialized_rtas(device, 0, true);
    if (SUCCEEDED(hr))
    {
        pthread_mutex_lock(&device->mutex);
        for (allocation = device->wici_residency.buffer_allocations;
                allocation; allocation = allocation->wici_next)
        {
            allocation->wici_rtas_rebuild_pending = false;
            if (allocation->wici_shadow_accounted &&
                    allocation->wici_rtas_serialized_size)
            {
                vkd3d_wici_notify_buffer_paging(device, allocation,
                        WICI_RESIDENCY_PAGE_IN, 0,
                        -(int64_t)allocation->wici_rtas_serialized_size);
                allocation->wici_shadow_accounted = false;
                allocation->wici_rtas_serialized_size = 0;
            }
        }
        for (i = 0; i < device->wici_residency.rtas_op_count; i++)
        {
            vkd3d_free(device->wici_residency.rtas_ops[i].serialized_data);
            device->wici_residency.rtas_ops[i].serialized_data = NULL;
            device->wici_residency.rtas_ops[i].serialized_size = 0;
        }
        pthread_mutex_unlock(&device->mutex);
    }
    return hr;

    /* Build-replay fallback retained for development diagnostics. The normal
     * path above restores the Vulkan-defined serialized representation so it
     * does not depend on mutable geometry or instance ring buffers. */
    pthread_mutex_lock(&device->mutex);
    if (!(ops = vkd3d_calloc(device->wici_residency.rtas_op_count,
            sizeof(*ops))))
    {
        pthread_mutex_unlock(&device->mutex);
        return E_OUTOFMEMORY;
    }
    for (i = 0; i < device->wici_residency.rtas_op_count; i++)
        if (vkd3d_wici_rtas_resource_pending(device,
                device->wici_residency.rtas_ops[i].resource_id))
            ops[op_count++] = &device->wici_residency.rtas_ops[i];
    pthread_mutex_unlock(&device->mutex);
    if (!op_count)
    {
        WARN("WiCi has %zu evicted RTAS allocations but no rebuild records.\n",
                pending_count);
        vkd3d_free(ops);
        return E_FAIL;
    }
    qsort(ops, op_count, sizeof(*ops), vkd3d_wici_rtas_op_compare);

    /* The scratch VA recorded with the original command list belongs to that
     * command allocator and is not guaranteed to remain valid until RESTORE.
     * Recompute the largest requirement and reuse one fresh scratch allocation
     * while replaying the serialized build commands. */
    for (i = 0; i < op_count; i++)
    {
        struct vkd3d_wici_rtas_op *op = ops[i];
        VkAccelerationStructureBuildSizesInfoKHR size_info;
        uint32_t *primitive_counts;
        uint32_t j;

        if (!op->build_info.geometryCount || !op->geometries || !op->ranges)
        {
            WARN("WiCi RTAS operation %zu has no independent build recipe.\n",
                    i);
            hr = E_FAIL;
            goto done;
        }
        if (!(primitive_counts = vkd3d_calloc(op->build_info.geometryCount,
                sizeof(*primitive_counts))))
        {
            hr = E_OUTOFMEMORY;
            goto done;
        }
        for (j = 0; j < op->build_info.geometryCount; j++)
            primitive_counts[j] = op->ranges[j].primitiveCount;
        memset(&size_info, 0, sizeof(size_info));
        size_info.sType =
                VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
        VK_CALL(vkGetAccelerationStructureBuildSizesKHR(device->vk_device,
                VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                &op->build_info, primitive_counts, &size_info));
        scratch_size = max(scratch_size, size_info.buildScratchSize);
        if (op->kind == VKD3D_WICI_RTAS_COPY)
        {
            if (op->build_info.type ==
                    VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR)
                temp_tlas_size = max(temp_tlas_size,
                        size_info.accelerationStructureSize);
            else
                temp_blas_size = max(temp_blas_size,
                        size_info.accelerationStructureSize);
        }
        vkd3d_free(primitive_counts);
    }
    scratch_size = align64(scratch_size,
            device->device_info.acceleration_structure_properties.
            minAccelerationStructureScratchOffsetAlignment);
    if (scratch_size)
    {
        if (FAILED(hr = d3d12_device_get_scratch_buffer(device,
                VKD3D_SCRATCH_POOL_KIND_DEVICE_STORAGE,
                scratch_size, ~0u, &scratch)))
            goto done;
        scratch_acquired = true;
        scratch_va = scratch.allocation.resource.va + scratch.offset;
    }
    if (FAILED(hr = vkd3d_wici_create_temp_rtas(device,
            temp_blas_size, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
            &temp_blas)) ||
            FAILED(hr = vkd3d_wici_create_temp_rtas(device,
            temp_tlas_size, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
            &temp_tlas)))
        goto done;

    memset(&pool_info, 0, sizeof(pool_info));
    pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    pool_info.queueFamilyIndex = queue->vk_family_index;
    if ((vr = VK_CALL(vkCreateCommandPool(device->vk_device,
            &pool_info, NULL, &command_pool))) < 0)
        goto done;
    memset(&allocate_info, 0, sizeof(allocate_info));
    allocate_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocate_info.commandPool = command_pool;
    allocate_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocate_info.commandBufferCount = 1;
    if ((vr = VK_CALL(vkAllocateCommandBuffers(device->vk_device,
            &allocate_info, &command_buffer))) < 0)
        goto done;
    memset(&begin_info, 0, sizeof(begin_info));
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if ((vr = VK_CALL(vkBeginCommandBuffer(command_buffer,
            &begin_info))) < 0)
        goto done;

    memset(&barrier, 0, sizeof(barrier));
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    barrier.srcStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    barrier.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
            VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    barrier.dstStageMask = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
    barrier.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR |
            VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
    memset(&dependency_info, 0, sizeof(dependency_info));
    dependency_info.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dependency_info.memoryBarrierCount = 1;
    dependency_info.pMemoryBarriers = &barrier;

    for (i = 0; i < op_count; i++)
    {
        struct vkd3d_wici_rtas_op *op = ops[i];
        if (op->kind == VKD3D_WICI_RTAS_BUILD)
        {
            VkAccelerationStructureBuildGeometryInfoKHR build_info =
                    op->build_info;
            const VkAccelerationStructureBuildRangeInfoKHR *ranges =
                    op->ranges;
            build_info.scratchData.deviceAddress = scratch_va;
            VK_CALL(vkCmdBuildAccelerationStructuresKHR(command_buffer,
                    1, &build_info, &ranges));
        }
        else
        {
            struct vkd3d_wici_temp_rtas *temp = op->build_info.type ==
                    VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR
                    ? &temp_tlas : &temp_blas;
            VkAccelerationStructureBuildGeometryInfoKHR build_info =
                    op->build_info;
            VkCopyAccelerationStructureInfoKHR copy_info = op->copy_info;
            const VkAccelerationStructureBuildRangeInfoKHR *ranges =
                    op->ranges;

            build_info.dstAccelerationStructure =
                    temp->acceleration_structure;
            build_info.scratchData.deviceAddress = scratch_va;
            VK_CALL(vkCmdBuildAccelerationStructuresKHR(command_buffer,
                    1, &build_info, &ranges));
            VK_CALL(vkCmdPipelineBarrier2(command_buffer, &dependency_info));
            copy_info.src = temp->acceleration_structure;
            copy_info.dst = op->dst;
            VK_CALL(vkCmdCopyAccelerationStructureKHR(command_buffer,
                    &copy_info));
        }
        VK_CALL(vkCmdPipelineBarrier2(command_buffer, &dependency_info));
    }
    if ((vr = VK_CALL(vkEndCommandBuffer(command_buffer))) < 0)
        goto done;
    memset(&command_info, 0, sizeof(command_info));
    command_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    command_info.commandBuffer = command_buffer;
    memset(&submit_info, 0, sizeof(submit_info));
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    submit_info.commandBufferInfoCount = 1;
    submit_info.pCommandBufferInfos = &command_info;
    if ((vr = VK_CALL(vkQueueSubmit2(queue->vk_queue,
            1, &submit_info, VK_NULL_HANDLE))) < 0)
        goto done;
    vr = VK_CALL(vkQueueWaitIdle(queue->vk_queue));

done:
    if (command_pool)
        VK_CALL(vkDestroyCommandPool(device->vk_device,
                command_pool, NULL));
    if (scratch_acquired)
        d3d12_device_return_scratch_buffer(device,
                VKD3D_SCRATCH_POOL_KIND_DEVICE_STORAGE, &scratch);
    vkd3d_wici_destroy_temp_rtas(device, &temp_blas);
    vkd3d_wici_destroy_temp_rtas(device, &temp_tlas);
    if (vr == VK_SUCCESS && SUCCEEDED(hr))
    {
        pthread_mutex_lock(&device->mutex);
        for (allocation = device->wici_residency.buffer_allocations;
                allocation; allocation = allocation->wici_next)
            allocation->wici_rtas_rebuild_pending = false;
        pthread_mutex_unlock(&device->mutex);
        INFO("WiCi rebuilt %zu RTAS operations across %zu allocations.\n",
                op_count, pending_count);
    }
    else
    {
        WARN("WiCi RTAS rebuild failed, vr %d, operations=%zu.\n",
                vr, op_count);
    }
    vkd3d_free(ops);
    return FAILED(hr) ? hr : hresult_from_vk_result(vr);
}

static void vkd3d_wici_destroy_image_shadow(struct d3d12_resource *resource)
{
    struct d3d12_device *device = resource->device;
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;

    if (resource->wici_shadow_buffer && !resource->wici_shadow_pooled)
        VK_CALL(vkDestroyBuffer(device->vk_device,
                resource->wici_shadow_buffer, NULL));
    if (resource->wici_shadow_memory.vk_memory &&
            !resource->wici_shadow_pooled)
        vkd3d_free_device_memory(device, &resource->wici_shadow_memory);
    vkd3d_free(resource->wici_shadow_regions);
    resource->wici_shadow_buffer = VK_NULL_HANDLE;
    memset(&resource->wici_shadow_memory, 0,
            sizeof(resource->wici_shadow_memory));
    resource->wici_shadow_regions = NULL;
    resource->wici_shadow_region_count = 0;
    resource->wici_shadow_size = 0;
    resource->wici_shadow_offset = 0;
    resource->wici_shadow_pooled = false;
}

static void vkd3d_wici_destroy_buffer_shadow(
        struct d3d12_device *device,
        struct vkd3d_memory_allocation *allocation)
{
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;

    if (allocation->wici_shadow_buffer && !allocation->wici_shadow_pooled)
        VK_CALL(vkDestroyBuffer(device->vk_device,
                allocation->wici_shadow_buffer, NULL));
    if (allocation->wici_shadow_memory.vk_memory &&
            !allocation->wici_shadow_pooled)
        vkd3d_free_device_memory(device, &allocation->wici_shadow_memory);
    allocation->wici_shadow_buffer = VK_NULL_HANDLE;
    memset(&allocation->wici_shadow_memory, 0,
            sizeof(allocation->wici_shadow_memory));
    allocation->wici_shadow_offset = 0;
    allocation->wici_shadow_pooled = false;
}

static void vkd3d_wici_destroy_paging_shadow_pool(
        struct d3d12_device *device)
{
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;

    if (device->wici_residency.paging_shadow_buffer)
        VK_CALL(vkDestroyBuffer(device->vk_device,
                device->wici_residency.paging_shadow_buffer, NULL));
    if (device->wici_residency.paging_shadow_memory.vk_memory)
        vkd3d_free_device_memory(device,
                &device->wici_residency.paging_shadow_memory);
    device->wici_residency.paging_shadow_buffer = VK_NULL_HANDLE;
    memset(&device->wici_residency.paging_shadow_memory, 0,
            sizeof(device->wici_residency.paging_shadow_memory));
    device->wici_residency.paging_shadow_size = 0;
}

static void vkd3d_wici_destroy_paging_backing_pool(
        struct d3d12_device *device)
{
    if (device->wici_residency.paging_backing_memory.vk_memory)
        vkd3d_free_device_memory(device,
                &device->wici_residency.paging_backing_memory);
    memset(&device->wici_residency.paging_backing_memory, 0,
            sizeof(device->wici_residency.paging_backing_memory));
    device->wici_residency.paging_backing_size = 0;
    device->wici_residency.paging_backing_resource_count = 0;
}

static void vkd3d_wici_free_image_backing(
        struct d3d12_resource *resource)
{
    struct d3d12_device *device = resource->device;

    if (!resource->private_mem.device_allocation.vk_memory)
        return;

    if (resource->wici_backing_pooled)
    {
        if (device->wici_residency.paging_backing_resource_count)
            device->wici_residency.paging_backing_resource_count--;
    }
    else if (resource->wici_backing_allocator_owned)
    {
        vkd3d_free_memory(device, &device->memory_allocator,
                &resource->private_mem);
    }
    else
    {
        vkd3d_free_device_memory(device,
                &resource->private_mem.device_allocation);
    }

    memset(&resource->private_mem, 0, sizeof(resource->private_mem));
    resource->wici_backing_offset = 0;
    resource->wici_backing_pooled = false;
    resource->wici_backing_allocator_owned = false;

    if (!device->wici_residency.paging_backing_resource_count)
        vkd3d_wici_destroy_paging_backing_pool(device);
}

static HRESULT vkd3d_wici_paging_batch_begin(
        struct d3d12_device *device, uint32_t phase)
{
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;
    struct vkd3d_queue *queue = device->memory_transfers.vkd3d_queue;
    struct vkd3d_wici_paging_batch *batch;
    VkCommandBufferAllocateInfo allocate_info;
    VkCommandPoolCreateInfo pool_info;
    VkCommandBufferBeginInfo begin_info;
    VkResult vr;

    if (device->wici_residency.paging_batch)
        return E_FAIL;
    if (!(batch = vkd3d_calloc(1, sizeof(*batch))))
        return E_OUTOFMEMORY;
    batch->phase = phase;
    batch->begin_time_ns = vkd3d_get_current_time_ns();

    memset(&pool_info, 0, sizeof(pool_info));
    pool_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    pool_info.queueFamilyIndex = queue->vk_family_index;
    if ((vr = VK_CALL(vkCreateCommandPool(device->vk_device,
            &pool_info, NULL, &batch->command_pool))) < 0)
        goto fail;

    memset(&allocate_info, 0, sizeof(allocate_info));
    allocate_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    allocate_info.commandPool = batch->command_pool;
    allocate_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocate_info.commandBufferCount = 1;
    if ((vr = VK_CALL(vkAllocateCommandBuffers(device->vk_device,
            &allocate_info, &batch->command_buffer))) < 0)
        goto fail;

    memset(&begin_info, 0, sizeof(begin_info));
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if ((vr = VK_CALL(vkBeginCommandBuffer(
            batch->command_buffer, &begin_info))) < 0)
        goto fail;
    device->wici_residency.paging_batch = batch;
    return S_OK;

fail:
    if (batch->command_pool)
        VK_CALL(vkDestroyCommandPool(device->vk_device,
                batch->command_pool, NULL));
    vkd3d_free(batch);
    return hresult_from_vk_result(vr);
}

static HRESULT vkd3d_wici_paging_batch_add_image(
        struct d3d12_device *device, struct d3d12_resource *resource)
{
    struct vkd3d_wici_paging_batch *batch =
            device->wici_residency.paging_batch;
    struct vkd3d_wici_paging_op *op;
    bool restore;

    if (!batch)
        return E_FAIL;
    if (!vkd3d_array_reserve((void **)&batch->ops, &batch->op_capacity,
            batch->op_count + 1, sizeof(*batch->ops)))
        return E_OUTOFMEMORY;
    restore = batch->phase == WICI_RESIDENCY_PHASE_RESTORE_BEGIN;
    if (restore)
        vkd3d_wici_record_shadow_copy(
                batch->command_buffer, resource, true);
    op = &batch->ops[batch->op_count++];
    memset(op, 0, sizeof(*op));
    op->kind = VKD3D_WICI_PAGING_OP_IMAGE;
    op->u.resource = resource;
    op->backing_offset = resource->wici_backing_offset;
    op->result = S_OK;
    batch->logical_bytes += resource->wici_backing_size;
    return S_OK;
}

static HRESULT vkd3d_wici_paging_batch_add_buffer(
        struct d3d12_device *device,
        struct vkd3d_memory_allocation *allocation)
{
    struct vkd3d_wici_paging_batch *batch =
            device->wici_residency.paging_batch;
    struct vkd3d_wici_paging_op *op;
    bool restore;

    if (!batch)
        return E_FAIL;
    if (!vkd3d_array_reserve((void **)&batch->ops, &batch->op_capacity,
            batch->op_count + 1, sizeof(*batch->ops)))
        return E_OUTOFMEMORY;
    restore = batch->phase == WICI_RESIDENCY_PHASE_RESTORE_BEGIN;
    if (restore)
        vkd3d_wici_record_buffer_copy(device, batch->command_buffer,
                allocation->wici_shadow_buffer,
                allocation->wici_shadow_offset,
                allocation->resource.vk_buffer, 0,
                allocation->wici_bind_size);
    op = &batch->ops[batch->op_count++];
    memset(op, 0, sizeof(*op));
    op->kind = VKD3D_WICI_PAGING_OP_BUFFER;
    op->u.allocation = allocation;
    op->backing_offset = allocation->wici_backing_offset;
    op->result = S_OK;
    batch->logical_bytes += allocation->wici_bind_size;
    return S_OK;
}

static HRESULT vkd3d_wici_paging_batch_prepare_shadow_pool(
        struct d3d12_device *device)
{
    struct vkd3d_wici_paging_batch *batch =
            device->wici_residency.paging_batch;
    VkDeviceSize total_size = 0;
    HRESULT hr;
    size_t i;

    if (!batch || batch->phase == WICI_RESIDENCY_PHASE_RESTORE_BEGIN)
        return E_FAIL;
    if (device->wici_residency.paging_shadow_buffer)
        return E_FAIL;

    for (i = 0; i < batch->op_count; i++)
    {
        struct vkd3d_wici_paging_op *op = &batch->ops[i];
        VkDeviceSize size;

        total_size = align(total_size, (VkDeviceSize)4096);
        op->shadow_offset = total_size;
        if (op->kind == VKD3D_WICI_PAGING_OP_IMAGE)
        {
            if (FAILED(hr = vkd3d_wici_prepare_shadow_layout(
                    op->u.resource)))
                return hr;
            size = op->u.resource->wici_shadow_size;
        }
        else
            size = op->u.allocation->wici_bind_size;
        if (size > ~(VkDeviceSize)0 - total_size)
            return E_OUTOFMEMORY;
        total_size += size;
    }
    total_size = align(total_size, (VkDeviceSize)4096);
    if (!total_size)
        return S_OK;

    if (FAILED(hr = vkd3d_create_buffer_explicit_usage(device,
            VK_BUFFER_USAGE_2_TRANSFER_SRC_BIT_KHR |
            VK_BUFFER_USAGE_2_TRANSFER_DST_BIT_KHR,
            total_size, "WiCi paging RAM shadow pool",
            &device->wici_residency.paging_shadow_buffer)))
        return hr;
    if (FAILED(hr = vkd3d_allocate_internal_buffer_memory(device,
            device->wici_residency.paging_shadow_buffer,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, 0,
            &device->wici_residency.paging_shadow_memory)))
    {
        vkd3d_wici_destroy_paging_shadow_pool(device);
        return hr;
    }
    device->wici_residency.paging_shadow_size = total_size;

    for (i = 0; i < batch->op_count; i++)
    {
        struct vkd3d_wici_paging_op *op = &batch->ops[i];
        if (op->kind == VKD3D_WICI_PAGING_OP_IMAGE)
        {
            struct d3d12_resource *resource = op->u.resource;
            uint32_t j;
            resource->wici_shadow_buffer =
                    device->wici_residency.paging_shadow_buffer;
            resource->wici_shadow_offset = op->shadow_offset;
            resource->wici_shadow_pooled = true;
            for (j = 0; j < resource->wici_shadow_region_count; j++)
                resource->wici_shadow_regions[j].bufferOffset +=
                        op->shadow_offset;
            vkd3d_wici_record_shadow_copy(
                    batch->command_buffer, resource, false);
        }
        else
        {
            struct vkd3d_memory_allocation *allocation = op->u.allocation;
            allocation->wici_shadow_buffer =
                    device->wici_residency.paging_shadow_buffer;
            allocation->wici_shadow_offset = op->shadow_offset;
            allocation->wici_shadow_pooled = true;
            vkd3d_wici_record_buffer_copy(device, batch->command_buffer,
                    allocation->resource.vk_buffer, 0,
                    allocation->wici_shadow_buffer,
                    allocation->wici_shadow_offset,
                    allocation->wici_bind_size);
        }
    }
    INFO("WiCi created shared RAM shadow pool, objects=%zu, bytes=%"PRIu64".\n",
            batch->op_count, (uint64_t)total_size);
    return S_OK;
}

static VkResult vkd3d_wici_paging_batch_submit_copy(
        struct d3d12_device *device)
{
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;
    struct vkd3d_queue *queue = device->memory_transfers.vkd3d_queue;
    struct vkd3d_wici_paging_batch *batch =
            device->wici_residency.paging_batch;
    VkCommandBufferSubmitInfo command_info;
    VkSubmitInfo2 submit_info;
    VkResult vr;

    if (!batch || !batch->command_buffer)
        return VK_ERROR_INITIALIZATION_FAILED;
    if ((vr = VK_CALL(vkEndCommandBuffer(batch->command_buffer))) < 0)
        return vr;
    if (!batch->op_count)
        return VK_SUCCESS;
    memset(&command_info, 0, sizeof(command_info));
    command_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    command_info.commandBuffer = batch->command_buffer;
    memset(&submit_info, 0, sizeof(submit_info));
    submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    submit_info.commandBufferInfoCount = 1;
    submit_info.pCommandBufferInfos = &command_info;
    if ((vr = VK_CALL(vkQueueSubmit2(queue->vk_queue,
            1, &submit_info, VK_NULL_HANDLE))) < 0)
        return vr;
    return VK_CALL(vkQueueWaitIdle(queue->vk_queue));
}

static HRESULT vkd3d_wici_paging_batch_prepare_backing_pool(
        struct d3d12_device *device)
{
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;
    struct vkd3d_wici_paging_batch *batch =
            device->wici_residency.paging_batch;
    VkMemoryPriorityAllocateInfoEXT priority_info;
    VkMemoryAllocateFlagsInfo flags_info;
    VkDeviceSize total_size = 0;
    uint32_t common_type_mask = ~0u;
    HRESULT hr;
    size_t i;

    if (!batch || batch->phase != WICI_RESIDENCY_PHASE_RESTORE_BEGIN)
        return E_FAIL;
    if (device->wici_residency.paging_backing_memory.vk_memory)
        return E_FAIL;

    /* Device-address buffers are deliberately not suballocated from the
     * shared image allocation.  Some of the game buffers keep long-lived
     * GPU addresses in RT workloads; a pooled sparse rebind was fast, but
     * eventually caused VK_ERROR_DEVICE_LOST.  Images do not expose BDA, so
     * keep the high-value allocation batching there and restore buffers with
     * their own VkDeviceMemory until a dedicated BDA arena is proven safe. */
    for (i = 0; i < batch->op_count; i++)
    {
        struct vkd3d_wici_paging_op *op = &batch->ops[i];
        VkMemoryRequirements requirements;
        VkDeviceSize size;
        uint32_t type_mask;

        if (op->kind == VKD3D_WICI_PAGING_OP_BUFFER)
        {
            struct vkd3d_memory_allocation *buffer_allocation =
                    op->u.allocation;

            VK_CALL(vkGetBufferMemoryRequirements(device->vk_device,
                    buffer_allocation->resource.vk_buffer, &requirements));
            type_mask = requirements.memoryTypeBits &
                    buffer_allocation->wici_memory_type_bits;
            memset(&priority_info, 0, sizeof(priority_info));
            priority_info.sType =
                    VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT;
            priority_info.priority = buffer_allocation->wici_restore_priority;
            memset(&flags_info, 0, sizeof(flags_info));
            flags_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
            flags_info.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
            flags_info.pNext = &priority_info;
            if (FAILED(hr = vkd3d_allocate_device_memory(device,
                    max(requirements.size,
                            buffer_allocation->wici_bind_size),
                    VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, type_mask,
                    &flags_info, false,
                    &buffer_allocation->device_allocation)))
                return hr;
            op->backing_offset = 0;
            buffer_allocation->wici_backing_offset = 0;
            buffer_allocation->wici_backing_pooled = false;
            continue;
        }

        VK_CALL(vkGetImageMemoryRequirements(device->vk_device,
                op->u.resource->res.vk_image, &requirements));
        size = max(requirements.size, op->u.resource->wici_backing_size);
        type_mask = requirements.memoryTypeBits;
        total_size = align(total_size,
                max(requirements.alignment, (VkDeviceSize)VKD3D_TILE_SIZE));
        op->backing_offset = total_size;
        if (size > ~(VkDeviceSize)0 - total_size)
            return E_OUTOFMEMORY;
        total_size += size;
        common_type_mask &= type_mask;
    }
    total_size = align(total_size, (VkDeviceSize)VKD3D_TILE_SIZE);
    if (!total_size)
        return S_OK;
    if (!common_type_mask)
    {
        WARN("WiCi cannot create one shared VRAM backing pool because "
                "resource memory type masks do not intersect.\n");
        return E_OUTOFMEMORY;
    }

    memset(&priority_info, 0, sizeof(priority_info));
    priority_info.sType = VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT;
    priority_info.priority = 1.0f;
    memset(&flags_info, 0, sizeof(flags_info));
    flags_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    flags_info.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    flags_info.pNext = &priority_info;
    if (FAILED(hr = vkd3d_allocate_device_memory(device, total_size,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, common_type_mask,
            &flags_info, false,
            &device->wici_residency.paging_backing_memory)))
        return hr;
    device->wici_residency.paging_backing_size = total_size;

    for (i = 0; i < batch->op_count; i++)
    {
        struct vkd3d_wici_paging_op *op = &batch->ops[i];
        struct vkd3d_device_memory_allocation allocation =
                device->wici_residency.paging_backing_memory;
        struct d3d12_resource *resource;

        if (op->kind != VKD3D_WICI_PAGING_OP_IMAGE)
            continue;
        resource = op->u.resource;
        allocation.size = resource->wici_backing_size;
        resource->private_mem.device_allocation = allocation;
        resource->private_mem.heap_type = D3D12_HEAP_TYPE_DEFAULT;
        resource->private_mem.resource.size = resource->wici_backing_size;
        resource->wici_backing_offset = op->backing_offset;
        resource->wici_backing_pooled = true;
        resource->wici_backing_allocator_owned = false;
        device->wici_residency.paging_backing_resource_count++;
    }
    INFO("WiCi created shared image VRAM backing pool, objects=%zu, bytes=%"PRIu64
            ", memory_type=%u.\n", batch->op_count, (uint64_t)total_size,
            device->wici_residency.paging_backing_memory.vk_memory_type);
    return S_OK;
}

static HRESULT vkd3d_wici_paging_batch_bind_op(
        struct d3d12_device *device,
        struct vkd3d_wici_paging_op *op, bool bind)
{
    if (op->kind == VKD3D_WICI_PAGING_OP_IMAGE)
    {
        struct d3d12_resource *resource = op->u.resource;
        return vkd3d_wici_bind_sparse_resource(resource,
                bind ? resource->private_mem.device_allocation.vk_memory
                        : VK_NULL_HANDLE);
    }
    else
    {
        struct vkd3d_memory_allocation *allocation = op->u.allocation;
        return vkd3d_wici_bind_sparse_buffer_memory(device,
                allocation->resource.vk_buffer,
                bind ? allocation->device_allocation.vk_memory
                        : VK_NULL_HANDLE,
                allocation->wici_bind_size, NULL);
    }
}

static VkResult vkd3d_wici_paging_batch_bind_all(
        struct d3d12_device *device, bool bind)
{
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;
    struct vkd3d_wici_paging_batch *batch =
            device->wici_residency.paging_batch;
    VkSparseImageMemoryBindInfo *image_infos = NULL;
    VkSparseImageOpaqueMemoryBindInfo *opaque_infos = NULL;
    VkSparseBufferMemoryBindInfo *buffer_infos = NULL;
    VkSparseImageMemoryBind *image_binds = NULL;
    VkSparseMemoryBind *opaque_binds = NULL;
    VkSparseMemoryBind *buffer_binds = NULL;
    size_t image_info_count = 0, opaque_info_count = 0;
    size_t buffer_info_count = 0, image_bind_count = 0;
    size_t opaque_bind_count = 0;
    size_t image_info_index = 0, opaque_info_index = 0;
    size_t buffer_info_index = 0, image_bind_index = 0;
    size_t opaque_bind_index = 0;
    VkBindSparseInfo bind_info;
    VkResult vr = VK_SUCCESS;
    size_t i;

    /* One vkQueueBindSparse can describe all buffers, image tiles and mip
     * tails in the transaction.  The old batching code removed thousands of
     * QueueWaitIdle calls, but still issued one sparse queue submission per
     * resource.  Build flat arrays and submit the whole transaction once. */
    for (i = 0; i < batch->op_count; i++)
    {
        if (batch->ops[i].kind == VKD3D_WICI_PAGING_OP_IMAGE)
        {
            const struct d3d12_sparse_info *sparse =
                    &batch->ops[i].u.resource->sparse;
            unsigned int standard_count = sparse->packed_mips.NumPackedMips
                    ? sparse->packed_mips.StartTileIndexInOverallResource
                    : sparse->tile_count;
            if (standard_count)
            {
                image_info_count++;
                image_bind_count += standard_count;
            }
            if (sparse->tile_count > standard_count)
            {
                opaque_info_count++;
                opaque_bind_count += sparse->tile_count - standard_count;
            }
        }
        else
            buffer_info_count++;
    }

    if ((image_info_count && !(image_infos = vkd3d_calloc(
            image_info_count, sizeof(*image_infos)))) ||
            (opaque_info_count && !(opaque_infos = vkd3d_calloc(
            opaque_info_count, sizeof(*opaque_infos)))) ||
            (buffer_info_count && !(buffer_infos = vkd3d_calloc(
            buffer_info_count, sizeof(*buffer_infos)))) ||
            (image_bind_count && !(image_binds = vkd3d_calloc(
            image_bind_count, sizeof(*image_binds)))) ||
            (opaque_bind_count && !(opaque_binds = vkd3d_calloc(
            opaque_bind_count, sizeof(*opaque_binds)))) ||
            (buffer_info_count && !(buffer_binds = vkd3d_calloc(
            buffer_info_count, sizeof(*buffer_binds)))))
    {
        vr = VK_ERROR_OUT_OF_HOST_MEMORY;
        goto done;
    }

    for (i = 0; i < batch->op_count; i++)
    {
        struct vkd3d_wici_paging_op *op = &batch->ops[i];

        if (op->kind == VKD3D_WICI_PAGING_OP_IMAGE)
        {
            struct d3d12_resource *resource = op->u.resource;
            struct d3d12_sparse_info *sparse = &resource->sparse;
            VkDeviceMemory memory = bind
                    ? resource->private_mem.device_allocation.vk_memory
                    : VK_NULL_HANDLE;
            unsigned int standard_count = sparse->packed_mips.NumPackedMips
                    ? sparse->packed_mips.StartTileIndexInOverallResource
                    : sparse->tile_count;
            unsigned int j;

            if (standard_count)
            {
                VkSparseImageMemoryBindInfo *info =
                        &image_infos[image_info_index++];
                info->image = resource->res.vk_image;
                info->bindCount = standard_count;
                info->pBinds = &image_binds[image_bind_index];
                for (j = 0; j < standard_count; j++)
                {
                    VkSparseImageMemoryBind *sparse_bind =
                            &image_binds[image_bind_index++];
                    sparse_bind->subresource = sparse->tiles[j].image.subresource;
                    sparse_bind->offset = sparse->tiles[j].image.offset;
                    sparse_bind->extent = sparse->tiles[j].image.extent;
                    sparse_bind->memory = memory;
                    sparse_bind->memoryOffset = bind
                            ? op->backing_offset +
                                    (VkDeviceSize)j * VKD3D_TILE_SIZE
                            : 0;
                }
            }
            if (sparse->tile_count > standard_count)
            {
                VkSparseImageOpaqueMemoryBindInfo *info =
                        &opaque_infos[opaque_info_index++];
                info->image = resource->res.vk_image;
                info->bindCount = sparse->tile_count - standard_count;
                info->pBinds = &opaque_binds[opaque_bind_index];
                for (j = standard_count; j < sparse->tile_count; j++)
                {
                    VkSparseMemoryBind *sparse_bind =
                            &opaque_binds[opaque_bind_index++];
                    sparse_bind->resourceOffset = sparse->tiles[j].buffer.offset;
                    sparse_bind->size = sparse->tiles[j].buffer.length;
                    sparse_bind->memory = memory;
                    sparse_bind->memoryOffset = bind
                            ? op->backing_offset +
                                    (VkDeviceSize)j * VKD3D_TILE_SIZE
                            : 0;
                }
            }
        }
        else
        {
            struct vkd3d_memory_allocation *allocation = op->u.allocation;
            VkSparseBufferMemoryBindInfo *info =
                    &buffer_infos[buffer_info_index];
            VkSparseMemoryBind *sparse_bind =
                    &buffer_binds[buffer_info_index++];
            info->buffer = allocation->resource.vk_buffer;
            info->bindCount = 1;
            info->pBinds = sparse_bind;
            sparse_bind->size = allocation->wici_bind_size;
            sparse_bind->memory = bind
                    ? allocation->device_allocation.vk_memory
                    : VK_NULL_HANDLE;
            sparse_bind->memoryOffset = bind ? op->backing_offset : 0;
        }
    }

    memset(&bind_info, 0, sizeof(bind_info));
    bind_info.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO;
    bind_info.bufferBindCount = buffer_info_count;
    bind_info.pBufferBinds = buffer_infos;
    bind_info.imageOpaqueBindCount = opaque_info_count;
    bind_info.pImageOpaqueBinds = opaque_infos;
    bind_info.imageBindCount = image_info_count;
    bind_info.pImageBinds = image_infos;
    device->wici_residency.paging_batch_bind_active = true;
    vr = VK_CALL(vkQueueBindSparse(
            device->internal_sparse_queue->vk_queue,
            1, &bind_info, VK_NULL_HANDLE));
    if (vr == VK_SUCCESS)
        vr = VK_CALL(vkQueueWaitIdle(
                device->internal_sparse_queue->vk_queue));
    device->wici_residency.paging_batch_bind_active = false;

    if (vr == VK_SUCCESS)
    {
        for (i = 0; i < batch->op_count; i++)
        {
            batch->ops[i].result = S_OK;
            if (batch->ops[i].kind == VKD3D_WICI_PAGING_OP_IMAGE)
            {
                struct d3d12_resource *resource = batch->ops[i].u.resource;
                struct d3d12_sparse_info *sparse = &resource->sparse;
                VkDeviceMemory memory = bind
                        ? resource->private_mem.device_allocation.vk_memory
                        : VK_NULL_HANDLE;
                unsigned int j;
                for (j = 0; j < sparse->tile_count; j++)
                {
                    sparse->tiles[j].vk_memory = memory;
                    sparse->tiles[j].vk_offset = bind
                            ? batch->ops[i].backing_offset +
                                    (VkDeviceSize)j * VKD3D_TILE_SIZE
                            : 0;
                }
            }
        }
    }

done:
    if (vr != VK_SUCCESS)
    {
        HRESULT hr = hresult_from_vk_result(vr);
        for (i = 0; i < batch->op_count; i++)
            batch->ops[i].result = hr;
    }
    vkd3d_free(image_infos);
    vkd3d_free(opaque_infos);
    vkd3d_free(buffer_infos);
    vkd3d_free(image_binds);
    vkd3d_free(opaque_binds);
    vkd3d_free(buffer_binds);
    return vr;
}

static void vkd3d_wici_paging_batch_release_ops(
        struct d3d12_device *device)
{
    struct vkd3d_wici_paging_batch *batch =
            device->wici_residency.paging_batch;
    size_t i;

    if (!batch)
        return;
    for (i = 0; i < batch->op_count; i++)
    {
        if (batch->ops[i].kind == VKD3D_WICI_PAGING_OP_IMAGE)
            d3d12_resource_decref(batch->ops[i].u.resource);
        else
            vkd3d_wici_release_buffer_allocation(
                    batch->ops[i].u.allocation);
    }
}

static void vkd3d_wici_paging_batch_destroy(
        struct d3d12_device *device)
{
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;
    struct vkd3d_wici_paging_batch *batch =
            device->wici_residency.paging_batch;

    if (!batch)
        return;
    if (batch->command_pool)
        VK_CALL(vkDestroyCommandPool(device->vk_device,
                batch->command_pool, NULL));
    vkd3d_free(batch->ops);
    vkd3d_free(batch);
    device->wici_residency.paging_batch = NULL;
}

static VkResult vkd3d_wici_paging_batch_finish_evict(
        struct d3d12_device *device)
{
    struct vkd3d_wici_paging_batch *batch =
            device->wici_residency.paging_batch;
    uint64_t finish_begin_ns, copy_done_ns, bind_done_ns, finalize_done_ns;
    VkResult vr;
    size_t i;

    if (!batch)
        return VK_ERROR_INITIALIZATION_FAILED;
    finish_begin_ns = vkd3d_get_current_time_ns();
    if (FAILED(vkd3d_wici_paging_batch_prepare_shadow_pool(device)))
        vr = VK_ERROR_OUT_OF_HOST_MEMORY;
    else
        vr = vkd3d_wici_paging_batch_submit_copy(device);
    copy_done_ns = vkd3d_get_current_time_ns();
    if (vr == VK_SUCCESS)
        vr = vkd3d_wici_paging_batch_bind_all(device, false);
    bind_done_ns = vkd3d_get_current_time_ns();

    for (i = 0; i < batch->op_count; i++)
    {
        struct vkd3d_wici_paging_op *op = &batch->ops[i];
        bool success = vr == VK_SUCCESS && SUCCEEDED(op->result);

        if (op->kind == VKD3D_WICI_PAGING_OP_IMAGE)
        {
            struct d3d12_resource *resource = op->u.resource;
            int64_t shadow_delta = 0;
            if (success)
            {
                vkd3d_wici_free_image_backing(resource);
            }
            else
                vkd3d_wici_destroy_image_shadow(resource);
            pthread_mutex_lock(&device->mutex);
            resource->wici_paging_state = success
                    ? VKD3D_WICI_PAGING_EVICTED
                    : VKD3D_WICI_PAGING_RESIDENT;
            if (success && !resource->wici_shadow_accounted)
            {
                resource->wici_shadow_accounted = true;
                shadow_delta = (int64_t)resource->wici_shadow_size;
            }
            pthread_mutex_unlock(&device->mutex);
            if (success)
                vkd3d_wici_notify_paging(resource,
                        WICI_RESIDENCY_PAGE_OUT,
                        -(int64_t)resource->wici_backing_size,
                        shadow_delta);
        }
        else
        {
            struct vkd3d_memory_allocation *allocation = op->u.allocation;
            int64_t shadow_delta = 0;
            if (success)
            {
                if (!allocation->wici_backing_pooled)
                    vkd3d_free_device_memory(device,
                            &allocation->device_allocation);
                else if (device->wici_residency.
                        paging_backing_resource_count)
                    device->wici_residency.
                            paging_backing_resource_count--;
                memset(&allocation->device_allocation, 0,
                        sizeof(allocation->device_allocation));
                allocation->wici_backing_offset = 0;
                allocation->wici_backing_pooled = false;
            }
            else
                vkd3d_wici_destroy_buffer_shadow(device, allocation);
            pthread_mutex_lock(&device->mutex);
            allocation->wici_paging_state = success
                    ? VKD3D_WICI_PAGING_EVICTED
                    : VKD3D_WICI_PAGING_RESIDENT;
            if (success && !allocation->wici_shadow_accounted)
            {
                allocation->wici_shadow_accounted = true;
                shadow_delta = (int64_t)allocation->wici_bind_size;
            }
            pthread_mutex_unlock(&device->mutex);
            if (success)
                vkd3d_wici_notify_buffer_paging(device, allocation,
                        WICI_RESIDENCY_PAGE_OUT,
                        -(int64_t)allocation->wici_bind_size,
                        shadow_delta);
        }
    }
    if (vr == VK_SUCCESS &&
            !device->wici_residency.paging_backing_resource_count)
        vkd3d_wici_destroy_paging_backing_pool(device);
    finalize_done_ns = vkd3d_get_current_time_ns();
    if (vr != VK_SUCCESS)
        vkd3d_wici_destroy_paging_shadow_pool(device);
    INFO("WiCi batched EVICT objects=%zu, bytes=%"PRIu64
            ", copy_submissions=1, bind_submissions=1, bind_waits=1, "
            "prepare_ms=%"PRIu64", copy_ms=%"PRIu64
            ", bind_ms=%"PRIu64", finalize_ms=%"PRIu64
            ", total_ms=%"PRIu64", result=%d.\n",
            batch->op_count, batch->logical_bytes,
            (finish_begin_ns - batch->begin_time_ns) / 1000000,
            (copy_done_ns - finish_begin_ns) / 1000000,
            (bind_done_ns - copy_done_ns) / 1000000,
            (finalize_done_ns - bind_done_ns) / 1000000,
            (finalize_done_ns - batch->begin_time_ns) / 1000000, vr);
    vkd3d_wici_paging_batch_release_ops(device);
    vkd3d_wici_paging_batch_destroy(device);
    return vr;
}

static void vkd3d_wici_paging_batch_rollback_restore(
        struct d3d12_device *device)
{
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;
    struct vkd3d_wici_paging_batch *batch =
            device->wici_residency.paging_batch;
    size_t i;

    (void)vkd3d_wici_paging_batch_bind_all(device, false);
    for (i = 0; i < batch->op_count; i++)
    {
        struct vkd3d_wici_paging_op *op = &batch->ops[i];
        if (op->kind == VKD3D_WICI_PAGING_OP_IMAGE)
        {
            struct d3d12_resource *resource = op->u.resource;
            vkd3d_wici_free_image_backing(resource);
            pthread_mutex_lock(&device->mutex);
            resource->wici_paging_state = VKD3D_WICI_PAGING_EVICTED;
            pthread_mutex_unlock(&device->mutex);
        }
        else
        {
            struct vkd3d_memory_allocation *allocation = op->u.allocation;
            if (allocation->device_allocation.vk_memory &&
                    !allocation->wici_backing_pooled)
                vkd3d_free_device_memory(device,
                        &allocation->device_allocation);
            memset(&allocation->device_allocation, 0,
                    sizeof(allocation->device_allocation));
            allocation->wici_backing_offset = 0;
            allocation->wici_backing_pooled = false;
            pthread_mutex_lock(&device->mutex);
            allocation->wici_paging_state = VKD3D_WICI_PAGING_EVICTED;
            pthread_mutex_unlock(&device->mutex);
        }
    }
    vkd3d_wici_destroy_paging_backing_pool(device);
}

static VkResult vkd3d_wici_paging_batch_finish_restore(
        struct d3d12_device *device)
{
    struct vkd3d_wici_paging_batch *batch =
            device->wici_residency.paging_batch;
    uint64_t finish_begin_ns, bind_done_ns, copy_done_ns, finalize_done_ns;
    VkResult vr;
    size_t i;

    if (!batch)
        return VK_ERROR_INITIALIZATION_FAILED;
    finish_begin_ns = vkd3d_get_current_time_ns();
    if (FAILED(vkd3d_wici_paging_batch_prepare_backing_pool(device)))
        vr = VK_ERROR_OUT_OF_DEVICE_MEMORY;
    else
        vr = vkd3d_wici_paging_batch_bind_all(device, true);
    bind_done_ns = vkd3d_get_current_time_ns();
    if (vr == VK_SUCCESS)
        vr = vkd3d_wici_paging_batch_submit_copy(device);
    copy_done_ns = vkd3d_get_current_time_ns();
    if (vr != VK_SUCCESS)
        vkd3d_wici_paging_batch_rollback_restore(device);
    else
    {
        for (i = 0; i < batch->op_count; i++)
        {
            struct vkd3d_wici_paging_op *op = &batch->ops[i];
            if (op->kind == VKD3D_WICI_PAGING_OP_IMAGE)
            {
                struct d3d12_resource *resource = op->u.resource;
                int64_t shadow_delta = resource->wici_shadow_accounted
                        ? -(int64_t)resource->wici_shadow_size : 0;
                resource->wici_shadow_accounted = false;
                vkd3d_wici_destroy_image_shadow(resource);
                pthread_mutex_lock(&device->mutex);
                resource->wici_paging_state =
                        VKD3D_WICI_PAGING_RESIDENT;
                pthread_mutex_unlock(&device->mutex);
                vkd3d_wici_notify_paging(resource,
                        WICI_RESIDENCY_PAGE_IN,
                        (int64_t)resource->wici_backing_size,
                        shadow_delta);
            }
            else
            {
                struct vkd3d_memory_allocation *allocation = op->u.allocation;
                int64_t shadow_delta = allocation->wici_shadow_accounted
                        ? -(int64_t)allocation->wici_bind_size : 0;
                allocation->wici_shadow_accounted = false;
                vkd3d_wici_destroy_buffer_shadow(device, allocation);
                pthread_mutex_lock(&device->mutex);
                allocation->wici_paging_state =
                        VKD3D_WICI_PAGING_RESIDENT;
                pthread_mutex_unlock(&device->mutex);
                vkd3d_wici_notify_buffer_paging(device, allocation,
                        WICI_RESIDENCY_PAGE_IN,
                        (int64_t)allocation->wici_bind_size,
                        shadow_delta);
            }
        }
        vkd3d_wici_destroy_paging_shadow_pool(device);
    }
    finalize_done_ns = vkd3d_get_current_time_ns();
    INFO("WiCi batched RESTORE objects=%zu, bytes=%"PRIu64
            ", copy_submissions=1, bind_submissions=1, bind_waits=1, "
            "prepare_ms=%"PRIu64", bind_ms=%"PRIu64
            ", copy_ms=%"PRIu64", finalize_ms=%"PRIu64
            ", total_ms=%"PRIu64", result=%d.\n",
            batch->op_count, batch->logical_bytes,
            (finish_begin_ns - batch->begin_time_ns) / 1000000,
            (bind_done_ns - finish_begin_ns) / 1000000,
            (copy_done_ns - bind_done_ns) / 1000000,
            (finalize_done_ns - copy_done_ns) / 1000000,
            (finalize_done_ns - batch->begin_time_ns) / 1000000, vr);
    vkd3d_wici_paging_batch_release_ops(device);
    vkd3d_wici_paging_batch_destroy(device);
    return vr;
}

static VkResult VKAPI_CALL vkd3d_wici_paging_phase(
        void *userdata, uint32_t phase)
{
    struct d3d12_device *device = userdata;
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;
    HRESULT hr = S_OK;
    VkResult vr = VK_SUCCESS;

    if (phase == WICI_RESIDENCY_PHASE_RESTORE_BEGIN &&
            device->wici_residency.paging_phase_active)
    {
        /* Explicit EVICT deliberately left this write gate owned by the
         * Layer control thread.  Continue the same transaction in-place. */
        hr = vkd3d_wici_paging_batch_begin(device, phase);
        return SUCCEEDED(hr) ? VK_SUCCESS : VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    if (phase == WICI_RESIDENCY_PHASE_EVICT_BEGIN ||
            phase == WICI_RESIDENCY_PHASE_RESTORE_BEGIN ||
            phase == WICI_RESIDENCY_PHASE_SUSPEND_BEGIN)
    {
        if (device->wici_residency.paging_phase_active)
            return VK_NOT_READY;
        /* Image backing can come from the normal vkd3d suballocator. Its
         * chunks may still have deferred zero-initialization commands queued
         * on memory_transfers. Flush those commands before taking the paging
         * write gate; otherwise freeing the final range can wait for a clear
         * submission which is itself blocked by this gate. */
        if (FAILED(hr = vkd3d_memory_transfer_queue_flush(
                &device->memory_transfers)))
            return VK_ERROR_UNKNOWN;
        rwlock_lock_write(&device->wici_residency.queue_gate);
        vr = VK_CALL(vkDeviceWaitIdle(device->vk_device));
        if (vr != VK_SUCCESS)
        {
            rwlock_unlock_write(&device->wici_residency.queue_gate);
            return vr;
        }
        device->wici_residency.paging_phase_active = true;
        vkd3d_wici_paging_gate_set_owner(device, true);
        if (FAILED(hr = vkd3d_wici_paging_batch_begin(device, phase)))
        {
            vkd3d_wici_paging_gate_set_owner(device, false);
            device->wici_residency.paging_phase_active = false;
            rwlock_unlock_write(&device->wici_residency.queue_gate);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        return VK_SUCCESS;
    }
    if (phase == WICI_RESIDENCY_PHASE_SUSPEND_COMMIT)
    {
        if (!device->wici_residency.paging_phase_active)
            return VK_NOT_READY;
        return vkd3d_wici_paging_batch_finish_evict(device);
    }
    if (phase != WICI_RESIDENCY_PHASE_EVICT_END &&
            phase != WICI_RESIDENCY_PHASE_RESTORE_END &&
            phase != WICI_RESIDENCY_PHASE_SUSPEND_ABORT)
        return VK_ERROR_INITIALIZATION_FAILED;
    if (!device->wici_residency.paging_phase_active)
        return VK_NOT_READY;
    if (phase == WICI_RESIDENCY_PHASE_SUSPEND_ABORT)
    {
        vkd3d_wici_paging_batch_release_ops(device);
        vkd3d_wici_paging_batch_destroy(device);
    }
    else if (phase == WICI_RESIDENCY_PHASE_EVICT_END)
        vr = vkd3d_wici_paging_batch_finish_evict(device);
    else
        vr = vkd3d_wici_paging_batch_finish_restore(device);
    if (phase == WICI_RESIDENCY_PHASE_RESTORE_END && vr != VK_SUCCESS)
        return vr;
    if (phase == WICI_RESIDENCY_PHASE_RESTORE_END)
    {
        hr = vkd3d_wici_rebuild_rtas(device);
        if (FAILED(hr))
            return VK_ERROR_UNKNOWN;
    }
    vkd3d_wici_paging_gate_set_owner(device, false);
    device->wici_residency.paging_phase_active = false;
    rwlock_unlock_write(&device->wici_residency.queue_gate);
    return vr == VK_SUCCESS && SUCCEEDED(hr)
            ? VK_SUCCESS : VK_ERROR_UNKNOWN;
}

static VkResult vkd3d_wici_page_out_buffer_allocation(
        struct d3d12_device *device, uint64_t resource_id,
        uint64_t *completed_bytes)
{
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;
    struct vkd3d_memory_allocation *allocation;
    struct vkd3d_device_memory_allocation new_shadow_memory;
    VkBuffer new_shadow_buffer = VK_NULL_HANDLE;
    bool new_shadow = false;
    bool own_gate;
    int64_t shadow_delta = 0;
    HRESULT hr;

    if (!(allocation = vkd3d_wici_acquire_buffer_allocation(
            device, resource_id)))
        return VK_ERROR_UNKNOWN;

    pthread_mutex_lock(&device->mutex);
    if (allocation->wici_paging_state !=
            VKD3D_WICI_PAGING_RESIDENT)
    {
        pthread_mutex_unlock(&device->mutex);
        vkd3d_wici_release_buffer_allocation(allocation);
        return allocation->wici_paging_state ==
                VKD3D_WICI_PAGING_EVICTED ? VK_SUCCESS : VK_NOT_READY;
    }
    allocation->wici_paging_state = VKD3D_WICI_PAGING_OUT;
    pthread_mutex_unlock(&device->mutex);

    if (device->wici_residency.paging_batch &&
            !allocation->wici_rtas_recreatable)
    {
        hr = vkd3d_wici_paging_batch_add_buffer(device, allocation);
        if (FAILED(hr))
        {
            pthread_mutex_lock(&device->mutex);
            allocation->wici_paging_state =
                    VKD3D_WICI_PAGING_RESIDENT;
            pthread_mutex_unlock(&device->mutex);
            vkd3d_wici_release_buffer_allocation(allocation);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        if (completed_bytes)
            *completed_bytes = allocation->wici_bind_size;
        return VK_SUCCESS;
    }

    /* Priority alone does not reduce NVIDIA's NVML per-process VRAM. Keep
     * the sparse VkBuffer (and therefore its BDA) alive, copy its contents to
     * a host-visible shadow, unbind it, and only then free VkDeviceMemory. */
    own_gate = !device->wici_residency.paging_phase_active;
    if (own_gate)
        rwlock_lock_write(&device->wici_residency.queue_gate);
    hr = own_gate ? hresult_from_vk_result(
            VK_CALL(vkDeviceWaitIdle(device->vk_device))) : S_OK;
    memset(&new_shadow_memory, 0, sizeof(new_shadow_memory));
    if (SUCCEEDED(hr) && allocation->wici_rtas_recreatable)
        hr = vkd3d_wici_transfer_serialized_rtas(device,
                allocation->wici_resource_id, false);
    if (SUCCEEDED(hr) && !allocation->wici_rtas_recreatable &&
            !allocation->wici_shadow_buffer)
    {
        hr = vkd3d_wici_create_buffer_migration_target(device,
                allocation, true, &new_shadow_buffer,
                &new_shadow_memory);
        if (SUCCEEDED(hr))
        {
            allocation->wici_shadow_buffer = new_shadow_buffer;
            allocation->wici_shadow_memory = new_shadow_memory;
            new_shadow = true;
        }
    }
    if (SUCCEEDED(hr) && !allocation->wici_rtas_recreatable)
        hr = vkd3d_wici_copy_buffer_allocation(device,
                allocation->resource.vk_buffer,
                allocation->wici_shadow_buffer,
                allocation->wici_bind_size);
    if (SUCCEEDED(hr))
        hr = vkd3d_wici_bind_sparse_buffer_memory(device,
                allocation->resource.vk_buffer,
                VK_NULL_HANDLE,
                allocation->wici_bind_size, NULL);
    if (SUCCEEDED(hr))
    {
        vkd3d_free_device_memory(device,
                &allocation->device_allocation);
        memset(&allocation->device_allocation, 0,
                sizeof(allocation->device_allocation));
    }
    if (own_gate)
        rwlock_unlock_write(&device->wici_residency.queue_gate);

    pthread_mutex_lock(&device->mutex);
    if (SUCCEEDED(hr))
    {
        allocation->wici_paging_state = VKD3D_WICI_PAGING_EVICTED;
        if (!allocation->wici_shadow_accounted)
        {
            allocation->wici_shadow_accounted = true;
            shadow_delta = (int64_t)(allocation->wici_rtas_recreatable
                    ? allocation->wici_rtas_serialized_size
                    : allocation->wici_bind_size);
        }
    }
    else
    {
        if (new_shadow)
        {
            VK_CALL(vkDestroyBuffer(device->vk_device,
                    allocation->wici_shadow_buffer, NULL));
            vkd3d_free_device_memory(device,
                    &allocation->wici_shadow_memory);
            allocation->wici_shadow_buffer = VK_NULL_HANDLE;
            memset(&allocation->wici_shadow_memory, 0,
                    sizeof(allocation->wici_shadow_memory));
        }
        allocation->wici_paging_state =
                allocation->device_allocation.vk_memory
                ? VKD3D_WICI_PAGING_RESIDENT
                : VKD3D_WICI_PAGING_EVICTED;
    }
    pthread_mutex_unlock(&device->mutex);

    if (SUCCEEDED(hr))
    {
        vkd3d_wici_notify_buffer_paging(device, allocation,
                WICI_RESIDENCY_PAGE_OUT,
                -(int64_t)allocation->wici_bind_size, shadow_delta);
        if (completed_bytes)
            *completed_bytes = allocation->wici_bind_size;
        INFO("WiCi evicted sparse buffer allocation %"PRIu64
                ", mode=%s, bytes=%"PRIu64".\n",
                allocation->wici_resource_id,
                allocation->wici_rtas_recreatable ? "rtas-serialized" : "ram",
                (uint64_t)allocation->wici_bind_size);
    }
    else
    {
        WARN("WiCi failed to migrate sparse buffer allocation %"PRIu64
                " to host memory, hr %#x.\n",
                allocation->wici_resource_id, (int)hr);
    }
    vkd3d_wici_release_buffer_allocation(allocation);
    return SUCCEEDED(hr) ? VK_SUCCESS : VK_ERROR_UNKNOWN;
}

static VkResult vkd3d_wici_page_in_buffer_allocation(
        struct d3d12_device *device, uint64_t resource_id,
        uint64_t *completed_bytes)
{
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;
    struct vkd3d_memory_allocation *allocation;
    VkMemoryAllocateFlagsInfo flags_info;
    VkMemoryPriorityAllocateInfoEXT priority_info;
    VkMemoryRequirements requirements;
    const char *failure_stage = "none";
    bool own_gate;
    int64_t shadow_delta = 0;
    uint32_t type_mask;
    HRESULT hr;

    if (!(allocation = vkd3d_wici_acquire_buffer_allocation(
            device, resource_id)))
        return VK_ERROR_UNKNOWN;

    pthread_mutex_lock(&device->mutex);
    if (allocation->wici_paging_state ==
            VKD3D_WICI_PAGING_RESIDENT)
    {
        pthread_mutex_unlock(&device->mutex);
        vkd3d_wici_release_buffer_allocation(allocation);
        return VK_SUCCESS;
    }
    if (allocation->wici_paging_state !=
            VKD3D_WICI_PAGING_EVICTED)
    {
        pthread_mutex_unlock(&device->mutex);
        vkd3d_wici_release_buffer_allocation(allocation);
        return VK_NOT_READY;
    }
    allocation->wici_paging_state = VKD3D_WICI_PAGING_IN;
    pthread_mutex_unlock(&device->mutex);

    if (!allocation->wici_rtas_recreatable &&
            (!allocation->wici_shadow_buffer ||
            (!allocation->wici_shadow_pooled &&
            !allocation->wici_shadow_memory.vk_memory)))
    {
        WARN("WiCi failed to restore sparse buffer allocation %"PRIu64
                ", stage=missing-shadow, bytes=%"PRIu64".\n",
                resource_id, (uint64_t)allocation->wici_bind_size);
        pthread_mutex_lock(&device->mutex);
        allocation->wici_paging_state = VKD3D_WICI_PAGING_EVICTED;
        pthread_mutex_unlock(&device->mutex);
        vkd3d_wici_release_buffer_allocation(allocation);
        return VK_ERROR_UNKNOWN;
    }

    if (device->wici_residency.paging_batch &&
            !allocation->wici_rtas_recreatable)
    {
        hr = vkd3d_wici_paging_batch_add_buffer(device, allocation);
        if (FAILED(hr))
        {
            pthread_mutex_lock(&device->mutex);
            allocation->wici_paging_state = VKD3D_WICI_PAGING_EVICTED;
            pthread_mutex_unlock(&device->mutex);
            vkd3d_wici_release_buffer_allocation(allocation);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        if (completed_bytes)
            *completed_bytes = allocation->wici_bind_size;
        return VK_SUCCESS;
    }

    own_gate = !device->wici_residency.paging_phase_active;
    if (own_gate)
        rwlock_lock_write(&device->wici_residency.queue_gate);
    VK_CALL(vkGetBufferMemoryRequirements(device->vk_device,
            allocation->resource.vk_buffer, &requirements));
    type_mask = requirements.memoryTypeBits &
            allocation->wici_memory_type_bits;
    memset(&flags_info, 0, sizeof(flags_info));
    flags_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    flags_info.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    memset(&priority_info, 0, sizeof(priority_info));
    priority_info.sType = VK_STRUCTURE_TYPE_MEMORY_PRIORITY_ALLOCATE_INFO_EXT;
    priority_info.priority = allocation->wici_restore_priority;
    flags_info.pNext = &priority_info;
    hr = vkd3d_allocate_device_memory(device,
            max(requirements.size, allocation->wici_bind_size),
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, type_mask,
            &flags_info, false, &allocation->device_allocation);
    if (FAILED(hr))
        failure_stage = "allocate";
    else if (device->wici_residency.paging_batch &&
            !allocation->wici_rtas_recreatable)
    {
        hr = vkd3d_wici_paging_batch_add_buffer(device, allocation);
        if (FAILED(hr))
        {
            vkd3d_free_device_memory(device,
                    &allocation->device_allocation);
            memset(&allocation->device_allocation, 0,
                    sizeof(allocation->device_allocation));
            pthread_mutex_lock(&device->mutex);
            allocation->wici_paging_state =
                    VKD3D_WICI_PAGING_EVICTED;
            pthread_mutex_unlock(&device->mutex);
            vkd3d_wici_release_buffer_allocation(allocation);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        if (completed_bytes)
            *completed_bytes = allocation->wici_bind_size;
        return VK_SUCCESS;
    }
    else
        hr = vkd3d_wici_bind_sparse_buffer_memory(device,
                allocation->resource.vk_buffer,
                allocation->device_allocation.vk_memory,
                allocation->wici_bind_size, NULL);
    if (FAILED(hr) && !strcmp(failure_stage, "none"))
        failure_stage = "bind";
    if (SUCCEEDED(hr) && !allocation->wici_rtas_recreatable)
    {
        hr = vkd3d_wici_copy_buffer_allocation(device,
                allocation->wici_shadow_buffer,
                allocation->resource.vk_buffer,
                allocation->wici_bind_size);
        if (FAILED(hr))
            failure_stage = "copy-shadow";
    }
    if (SUCCEEDED(hr) && !allocation->wici_rtas_recreatable)
    {
        VK_CALL(vkDestroyBuffer(device->vk_device,
                allocation->wici_shadow_buffer, NULL));
        vkd3d_free_device_memory(device, &allocation->wici_shadow_memory);
        allocation->wici_shadow_buffer = VK_NULL_HANDLE;
        memset(&allocation->wici_shadow_memory, 0,
                sizeof(allocation->wici_shadow_memory));
        if (allocation->wici_shadow_accounted)
        {
            shadow_delta = -(int64_t)allocation->wici_bind_size;
            allocation->wici_shadow_accounted = false;
        }
    }
    if (FAILED(hr) && allocation->device_allocation.vk_memory)
    {
        vkd3d_wici_bind_sparse_buffer_memory(device,
                allocation->resource.vk_buffer,
                VK_NULL_HANDLE,
                allocation->wici_bind_size, NULL);
        vkd3d_free_device_memory(device,
                &allocation->device_allocation);
        memset(&allocation->device_allocation, 0,
                sizeof(allocation->device_allocation));
    }
    if (own_gate)
        rwlock_unlock_write(&device->wici_residency.queue_gate);

    pthread_mutex_lock(&device->mutex);
    allocation->wici_paging_state = SUCCEEDED(hr)
            ? VKD3D_WICI_PAGING_RESIDENT
            : VKD3D_WICI_PAGING_EVICTED;
    if (SUCCEEDED(hr) && allocation->wici_rtas_recreatable)
        allocation->wici_rtas_rebuild_pending = true;
    pthread_mutex_unlock(&device->mutex);

    if (SUCCEEDED(hr))
    {
        vkd3d_wici_notify_buffer_paging(device, allocation,
                WICI_RESIDENCY_PAGE_IN,
                (int64_t)allocation->wici_bind_size, shadow_delta);
        if (completed_bytes)
            *completed_bytes = allocation->wici_bind_size;
        INFO("WiCi restored sparse buffer allocation %"PRIu64
                " from host memory, bytes=%"PRIu64".\n",
                allocation->wici_resource_id,
                (uint64_t)allocation->wici_bind_size);
    }
    else
    {
        WARN("WiCi failed to restore sparse buffer allocation %"PRIu64
                " from host memory, stage=%s, hr %#x, bytes=%"PRIu64
                ", requirements=%"PRIu64", type_mask=%#x, "
                "original_type_mask=%#x, rtas=%u.\n",
                allocation->wici_resource_id, failure_stage, (int)hr,
                (uint64_t)allocation->wici_bind_size,
                (uint64_t)requirements.size, type_mask,
                allocation->wici_memory_type_bits,
                allocation->wici_rtas_recreatable);
    }
    vkd3d_wici_release_buffer_allocation(allocation);
    return SUCCEEDED(hr) ? VK_SUCCESS : VK_ERROR_OUT_OF_DEVICE_MEMORY;
}

static VkResult VKAPI_CALL vkd3d_wici_page_out_resource(
        void *userdata, uint64_t resource_id,
        uint64_t target_bytes, uint64_t *completed_bytes)
{
    struct d3d12_device *device = userdata;
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;
    struct d3d12_resource *resource;
    bool new_shadow;
    bool own_gate;
    int64_t shadow_delta = 0;
    HRESULT hr;

    (void)target_bytes;
    if (completed_bytes)
        *completed_bytes = 0;
    if (!(resource = vkd3d_wici_acquire_resource(device, resource_id)))
        return vkd3d_wici_page_out_buffer_allocation(
                device, resource_id, completed_bytes);

    pthread_mutex_lock(&device->mutex);
    if (resource->wici_paging_state != VKD3D_WICI_PAGING_RESIDENT)
    {
        pthread_mutex_unlock(&device->mutex);
        d3d12_resource_decref(resource);
        return VK_NOT_READY;
    }
    resource->wici_paging_state = VKD3D_WICI_PAGING_OUT;
    pthread_mutex_unlock(&device->mutex);

    if (device->wici_residency.paging_batch)
    {
        new_shadow = !resource->wici_shadow_regions;
        hr = vkd3d_wici_prepare_shadow_layout(resource);
        if (SUCCEEDED(hr))
            hr = vkd3d_wici_paging_batch_add_image(device, resource);
        if (FAILED(hr))
        {
            if (new_shadow)
                vkd3d_wici_destroy_image_shadow(resource);
            pthread_mutex_lock(&device->mutex);
            resource->wici_paging_state = VKD3D_WICI_PAGING_RESIDENT;
            pthread_mutex_unlock(&device->mutex);
            d3d12_resource_decref(resource);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        if (completed_bytes)
            *completed_bytes = resource->wici_backing_size;
        return VK_SUCCESS;
    }

    own_gate = !device->wici_residency.paging_phase_active;
    if (own_gate)
        rwlock_lock_write(&device->wici_residency.queue_gate);
    hr = own_gate ? hresult_from_vk_result(
            VK_CALL(vkDeviceWaitIdle(device->vk_device))) : S_OK;
    if (SUCCEEDED(hr) &&
            SUCCEEDED(hr = vkd3d_wici_create_shadow(resource)) &&
            SUCCEEDED(hr = vkd3d_wici_copy_shadow(resource, false)) &&
            SUCCEEDED(hr = vkd3d_wici_bind_sparse_resource(
                    resource, VK_NULL_HANDLE)))
    {
        vkd3d_wici_free_image_backing(resource);
    }
    if (own_gate)
        rwlock_unlock_write(&device->wici_residency.queue_gate);

    pthread_mutex_lock(&device->mutex);
    if (SUCCEEDED(hr))
    {
        resource->wici_paging_state = VKD3D_WICI_PAGING_EVICTED;
        if (!resource->wici_shadow_accounted)
        {
            resource->wici_shadow_accounted = true;
            shadow_delta = (int64_t)resource->wici_shadow_size;
        }
    }
    else
    {
        resource->wici_paging_state =
                resource->private_mem.device_allocation.vk_memory
                ? VKD3D_WICI_PAGING_RESIDENT
                : VKD3D_WICI_PAGING_EVICTED;
    }
    pthread_mutex_unlock(&device->mutex);

    if (SUCCEEDED(hr))
    {
        vkd3d_wici_notify_paging(
                resource, WICI_RESIDENCY_PAGE_OUT,
                -(int64_t)resource->wici_backing_size, shadow_delta);
        if (completed_bytes)
            *completed_bytes = resource->wici_backing_size;
    }
    d3d12_resource_decref(resource);
    return SUCCEEDED(hr) ? VK_SUCCESS : VK_ERROR_UNKNOWN;
}

static VkResult VKAPI_CALL vkd3d_wici_page_in_resource(
        void *userdata, uint64_t resource_id,
        uint64_t target_bytes, uint64_t *completed_bytes)
{
    struct d3d12_device *device = userdata;
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;
    struct d3d12_resource *resource;
    VkMemoryRequirements requirements;
    const char *failure_stage = "none";
    bool own_gate;
    int64_t shadow_delta = 0;
    HRESULT hr = S_OK;

    (void)target_bytes;
    if (completed_bytes)
        *completed_bytes = 0;
    if (!(resource = vkd3d_wici_acquire_resource(device, resource_id)))
        return vkd3d_wici_page_in_buffer_allocation(
                device, resource_id, completed_bytes);

    pthread_mutex_lock(&device->mutex);
    if (resource->wici_paging_state == VKD3D_WICI_PAGING_RESIDENT)
    {
        pthread_mutex_unlock(&device->mutex);
        d3d12_resource_decref(resource);
        return VK_SUCCESS;
    }
    if (resource->wici_paging_state != VKD3D_WICI_PAGING_EVICTED)
    {
        pthread_mutex_unlock(&device->mutex);
        d3d12_resource_decref(resource);
        return VK_NOT_READY;
    }
    resource->wici_paging_state = VKD3D_WICI_PAGING_IN;
    pthread_mutex_unlock(&device->mutex);

    if (device->wici_residency.paging_batch)
    {
        hr = vkd3d_wici_paging_batch_add_image(device, resource);
        if (FAILED(hr))
        {
            pthread_mutex_lock(&device->mutex);
            resource->wici_paging_state = VKD3D_WICI_PAGING_EVICTED;
            pthread_mutex_unlock(&device->mutex);
            d3d12_resource_decref(resource);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        if (completed_bytes)
            *completed_bytes = resource->wici_backing_size;
        return VK_SUCCESS;
    }

    own_gate = !device->wici_residency.paging_phase_active;
    if (own_gate)
        rwlock_lock_write(&device->wici_residency.queue_gate);
    VK_CALL(vkGetImageMemoryRequirements(
            device->vk_device, resource->res.vk_image, &requirements));
    if (FAILED(hr = vkd3d_allocate_device_memory(
            device, resource->wici_backing_size,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            requirements.memoryTypeBits, NULL, false,
            &resource->private_mem.device_allocation)))
    {
        failure_stage = "allocate";
        goto done;
    }
    resource->private_mem.heap_type = D3D12_HEAP_TYPE_DEFAULT;
    resource->private_mem.resource.size = resource->wici_backing_size;
    if (device->wici_residency.paging_batch)
    {
        hr = vkd3d_wici_paging_batch_add_image(device, resource);
        if (FAILED(hr))
        {
            vkd3d_free_device_memory(device,
                    &resource->private_mem.device_allocation);
            memset(&resource->private_mem, 0,
                    sizeof(resource->private_mem));
            pthread_mutex_lock(&device->mutex);
            resource->wici_paging_state = VKD3D_WICI_PAGING_EVICTED;
            pthread_mutex_unlock(&device->mutex);
            d3d12_resource_decref(resource);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
        }
        if (completed_bytes)
            *completed_bytes = resource->wici_backing_size;
        return VK_SUCCESS;
    }
    if (FAILED(hr = vkd3d_wici_bind_sparse_resource(resource,
            resource->private_mem.device_allocation.vk_memory)))
        failure_stage = "bind";
    else if (FAILED(hr = vkd3d_wici_copy_shadow(resource, true)))
        failure_stage = "copy-shadow";
    if (FAILED(hr))
    {
        if (resource->private_mem.device_allocation.vk_memory)
        {
            vkd3d_wici_bind_sparse_resource(resource, VK_NULL_HANDLE);
            vkd3d_wici_free_image_backing(resource);
        }
    }
    if (SUCCEEDED(hr))
    {
        VK_CALL(vkDestroyBuffer(device->vk_device,
                resource->wici_shadow_buffer, NULL));
        vkd3d_free_device_memory(device, &resource->wici_shadow_memory);
        vkd3d_free(resource->wici_shadow_regions);
        resource->wici_shadow_buffer = VK_NULL_HANDLE;
        memset(&resource->wici_shadow_memory, 0,
                sizeof(resource->wici_shadow_memory));
        resource->wici_shadow_regions = NULL;
        resource->wici_shadow_region_count = 0;
        if (resource->wici_shadow_accounted)
        {
            shadow_delta = -(int64_t)resource->wici_shadow_size;
            resource->wici_shadow_accounted = false;
        }
        resource->wici_shadow_size = 0;
    }

done:
    if (FAILED(hr))
    {
        WARN("WiCi failed to restore sparse image resource %"PRIu64
                ", stage=%s, hr=%#x, backing=%"PRIu64
                ", shadow=%"PRIu64", memory_type_bits=%#x, "
                "format=%u, extent=%"PRIu64"x%ux%u, mips=%u.\n",
                resource_id, failure_stage, (int)hr,
                resource->wici_backing_size,
                resource->wici_shadow_size,
                requirements.memoryTypeBits,
                resource->desc.Format, resource->desc.Width,
                resource->desc.Height, resource->desc.DepthOrArraySize,
                resource->desc.MipLevels);
    }
    if (own_gate)
        rwlock_unlock_write(&device->wici_residency.queue_gate);
    pthread_mutex_lock(&device->mutex);
    resource->wici_paging_state = SUCCEEDED(hr)
            ? VKD3D_WICI_PAGING_RESIDENT
            : VKD3D_WICI_PAGING_EVICTED;
    pthread_mutex_unlock(&device->mutex);

    if (SUCCEEDED(hr))
    {
        vkd3d_wici_notify_paging(
                resource, WICI_RESIDENCY_PAGE_IN,
                (int64_t)resource->wici_backing_size, shadow_delta);
        if (completed_bytes)
            *completed_bytes = resource->wici_backing_size;
    }
    d3d12_resource_decref(resource);
    return SUCCEEDED(hr) ? VK_SUCCESS : VK_ERROR_OUT_OF_DEVICE_MEMORY;
}

HRESULT vkd3d_wici_register_paging_backend(struct d3d12_device *device)
{
    WiciResidencyPagingCallbacks callbacks;
    VkResult vr;

    if (!device->wici_residency.enabled)
        return S_OK;
    memset(&callbacks, 0, sizeof(callbacks));
    callbacks.struct_size = sizeof(callbacks);
    callbacks.callbacks_version =
            WICI_RESIDENCY_PAGING_CALLBACKS_VERSION;
    callbacks.userdata = device;
    callbacks.page_out_resource = vkd3d_wici_page_out_resource;
    callbacks.page_in_resource = vkd3d_wici_page_in_resource;
    callbacks.paging_phase = vkd3d_wici_paging_phase;
    vr = device->wici_residency.register_paging_callbacks(
            device->vk_device, &callbacks);
    if (vr != VK_SUCCESS)
        return hresult_from_vk_result(vr);
    device->wici_residency.callbacks_registered = true;
    return S_OK;
}

void vkd3d_wici_residency_cleanup(struct d3d12_device *device)
{
    size_t i;

    if (device->wici_residency.paging_batch)
    {
        vkd3d_wici_paging_batch_release_ops(device);
        vkd3d_wici_paging_batch_destroy(device);
    }
    vkd3d_wici_destroy_paging_shadow_pool(device);
    vkd3d_wici_destroy_paging_backing_pool(device);
    if (device->wici_residency.callbacks_registered)
    {
        device->wici_residency.unregister_paging_callbacks(
                device->vk_device);
        device->wici_residency.callbacks_registered = false;
    }
    for (i = 0; i < device->wici_residency.rtas_op_count; i++)
        vkd3d_wici_free_rtas_op(&device->wici_residency.rtas_ops[i]);
    vkd3d_free(device->wici_residency.rtas_ops);
    device->wici_residency.rtas_ops = NULL;
    device->wici_residency.rtas_op_count = 0;
    device->wici_residency.rtas_op_capacity = 0;
    if (device->wici_residency.rtas_index_initialized)
    {
        hash_map_free(&device->wici_residency.rtas_index);
        device->wici_residency.rtas_index_initialized = false;
    }
}

void vkd3d_wici_submission_begin(struct d3d12_resource *resource)
{
    if (resource && resource->wici_registered)
        vkd3d_atomic_uint32_increment(
                &resource->wici_inflight_count,
                vkd3d_memory_order_release);
}

void vkd3d_wici_submission_end(struct d3d12_resource *resource)
{
    if (resource && resource->wici_registered &&
            vkd3d_atomic_uint32_load_explicit(
            &resource->wici_inflight_count,
            vkd3d_memory_order_relaxed))
        vkd3d_atomic_uint32_decrement(
                &resource->wici_inflight_count,
                vkd3d_memory_order_release);
}

static void vkd3d_wici_append_resource_id(uint64_t *resource_ids,
        uint32_t *count, uint64_t resource_id)
{
    uint32_t i;

    if (!resource_id)
        return;
    for (i = 0; i < *count; i++)
        if (resource_ids[i] == resource_id)
            return;
    resource_ids[(*count)++] = resource_id;
}

HRESULT vkd3d_wici_prepare_resources(struct d3d12_device *device,
        struct d3d12_resource **resources, size_t resource_count,
        const uint64_t *extra_resource_ids, size_t extra_resource_count)
{
    uint64_t *resource_ids;
    uint32_t count = 0;
    size_t i;
    VkResult vr;

    if (!device->wici_residency.enabled ||
            !device->wici_residency.prepare_resources)
        return S_OK;
    if (!resource_count && !extra_resource_count)
        return hresult_from_vk_result(
                device->wici_residency.prepare_resources(
                        device->vk_device, 0, NULL));
    if (!(resource_ids = vkd3d_calloc(
            resource_count * 3 + extra_resource_count,
            sizeof(*resource_ids))))
        return E_OUTOFMEMORY;
    for (i = 0; i < resource_count; i++)
    {
        struct d3d12_resource *resource = resources[i];

        if (!resource)
            continue;
        if (resource->wici_registered)
            vkd3d_wici_append_resource_id(resource_ids, &count,
                    resource->wici_resource_id);
        if (resource->mem.wici_registered)
            vkd3d_wici_append_resource_id(resource_ids, &count,
                    resource->mem.wici_resource_id);
        if (resource->private_mem.wici_registered)
            vkd3d_wici_append_resource_id(resource_ids, &count,
                    resource->private_mem.wici_resource_id);
    }
    for (i = 0; i < extra_resource_count; i++)
        vkd3d_wici_append_resource_id(resource_ids, &count,
                extra_resource_ids[i]);
    vr = count ? device->wici_residency.prepare_resources(
            device->vk_device, count, resource_ids) : VK_SUCCESS;
    vkd3d_free(resource_ids);
    return hresult_from_vk_result(vr);
}

void vkd3d_wici_resource_cleanup_backing(
        struct d3d12_resource *resource)
{
    struct d3d12_device *device = resource->device;
    const struct vkd3d_vk_device_procs *vk_procs = &device->vk_procs;

    if (resource->wici_shadow_buffer && !resource->wici_shadow_pooled)
        VK_CALL(vkDestroyBuffer(device->vk_device,
                resource->wici_shadow_buffer, NULL));
    if (resource->wici_shadow_memory.vk_memory &&
            !resource->wici_shadow_pooled)
        vkd3d_free_device_memory(
                device, &resource->wici_shadow_memory);
    vkd3d_free(resource->wici_shadow_regions);
    resource->wici_shadow_buffer = VK_NULL_HANDLE;
    memset(&resource->wici_shadow_memory, 0,
            sizeof(resource->wici_shadow_memory));
    resource->wici_shadow_regions = NULL;
    resource->wici_shadow_offset = 0;
    resource->wici_shadow_pooled = false;

    if ((resource->flags & VKD3D_RESOURCE_WICI_SPARSE_BACKING) &&
            resource->private_mem.device_allocation.vk_memory)
    {
        vkd3d_wici_free_image_backing(resource);
    }
}
