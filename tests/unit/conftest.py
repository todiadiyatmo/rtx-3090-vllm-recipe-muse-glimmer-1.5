"""Lets vLLM build its CUDA configuration for an RTX 3090 in a container without a GPU."""

import vllm.platforms as platforms
from vllm.platforms.cuda import NonNvmlCudaPlatform
from vllm.platforms.interface import DeviceCapability


class RTX3090Platform(NonNvmlCudaPlatform):
    @classmethod
    def get_device_capability(cls, device_id: int = 0) -> DeviceCapability:
        return DeviceCapability(8, 6)


# Before any vLLM module binds `current_platform`.
platforms._current_platform = RTX3090Platform()
