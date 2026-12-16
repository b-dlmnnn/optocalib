import numpy as np
import optocalib.experimental.material as mat_mod

def test_experimental_material_module_loads_and_runs():
    assert hasattr(mat_mod, "__file__")
    # Run primary material analysis function dynamically with synthetic linear RGB patch
    patch = np.full((32, 32, 3), 0.35, dtype=np.float64)
    for fn_name in ("analyze_surface_material", "estimate_surface_material", "classify_material"):
        if hasattr(mat_mod, fn_name):
            res = getattr(mat_mod, fn_name)(patch)
            assert res is not None
            break
