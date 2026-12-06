"""Isolated augmented-MFE research worker; installed backend remains unchanged."""
from optical_design_optimizer.zemax import worker,zosapi
from native_rms_augmented import augmented_component_backend

if __name__=='__main__':
    zosapi.ZOSAPIBackend=augmented_component_backend(zosapi.ZOSAPIBackend)
    worker.main()
