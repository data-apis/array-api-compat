import numpy as np
import pytest

da = pytest.importorskip("dask.array")


@pytest.mark.parametrize("shape", [(2, 2), (4, 2)])
def test_dask_svdvals_uses_the_supported_reduced_decomposition(shape):
    from array_api_compat.dask import array as xp

    values = np.zeros(shape)
    values[0, 0] = 3
    values[1, 1] = 2
    array = da.from_array(values, chunks=(2, 2))

    result = xp.linalg.svdvals(array)

    assert isinstance(result, da.Array)
    np.testing.assert_allclose(result.compute(), np.linalg.svd(values, compute_uv=False))
