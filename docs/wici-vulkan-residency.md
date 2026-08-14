# WiCi experimental Vulkan residency backend

This branch carries the vkd3d-proton side of WiCi's transparent residency
prototype. It keeps D3D12 resource identity and Vulkan sparse resource objects
alive while physical backing is evicted and later restored by the WiCi Vulkan
control layer.

The implementation is experimental and disabled unless the WiCi runtime
integration explicitly enables it. It is intended for D3D12 applications that
run through vkd3d-proton; it is not a general replacement for a Vulkan driver
memory manager.

## Current validated mode

On Cyberpunk 2077 with ray tracing, sparse image paging is the reliable mode.
The accepted run evicted 2,991,521,792 bytes in about 7.18 seconds and restored
them in about 17.19 seconds without changing the server PID or dropping the RPC
connection. Frame delivery resumed after restore.

Sparse BDA buffer paging remains opt-in. On the tested NVIDIA stack it caused a
large steady-state performance regression and intermittent Xid 109 timeouts,
even while resources were resident. The scheduler profile therefore disables
runtime sparse buffers by default until that path is replaced or stabilized.

## Integration

The matching Vulkan layer, SSD checkpoint implementation, RPC gate, launcher,
tests, and runtime profiles live in the WiCi Multitask-scheduler repository.
Build this branch normally with Meson; `libs/vkd3d/wici_swap.c` is part of the
vkd3d-proton static library.
