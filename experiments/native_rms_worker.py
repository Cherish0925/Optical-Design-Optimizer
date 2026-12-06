"""Isolated research worker using the installed backend with native RMS components."""
from optical_design_optimizer.zemax import worker, zosapi
from native_rms_components import component_backend

if __name__ == '__main__':
    zosapi.ZOSAPIBackend = component_backend(zosapi.ZOSAPIBackend)
    worker.main()
