"""Optional bulk-original-row component worker, with native final verification."""
from optical_design_optimizer.zemax import worker, zosapi
from native_rms_augmented import augmented_component_backend

if __name__ == '__main__':
    zosapi.ZOSAPIBackend = augmented_component_backend(zosapi.ZOSAPIBackend,
                                                     original_value_source='merit_file')
    worker.main()
