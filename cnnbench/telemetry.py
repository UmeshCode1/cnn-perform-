"""Read a device-wide NVIDIA GPU energy counter when the driver exposes it."""


def gpu_energy_counter(device):
    if device.type != "cuda":
        return None
    import torch
    try:
        import pynvml as nvml
    except ImportError:
        return None
    properties = torch.cuda.get_device_properties(device)
    uuid = str(getattr(properties, "uuid", ""))
    if not uuid:
        return None
    try:
        nvml.nvmlInit()
        try:
            handle = nvml.nvmlDeviceGetHandleByUUID(uuid if uuid.startswith("GPU-") else f"GPU-{uuid}")
            return nvml.nvmlDeviceGetTotalEnergyConsumption(handle) / 1000
        finally:
            nvml.nvmlShutdown()
    except nvml.NVMLError:
        return None
