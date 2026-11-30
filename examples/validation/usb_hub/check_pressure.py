"""Check the ported rest-pressure kernel against an analytical deformed tetrahedron."""

import json
from types import SimpleNamespace

import numpy as np
import quadrants as qd
import torch

import genesis as gs


@qd.kernel
def evaluate(handler: qd.template(), result: qd.template()):
    vertices = qd.Matrix.zero(gs.qd_float, 3, 4)
    for i in qd.static(range(4)):
        vertices[:, i] = handler.rest_vertices[i]
    vertices[0, 0] *= 2.0
    pressure, gradient = handler._rest_pressure(
        0, vertices, qd.Vector([0.1, 0.2, 0.3, 0.4]),
        qd.Vector([0, 1, 2, 3]), qd.Matrix.identity(gs.qd_float, 3) / 0.002,
    )
    result[0] = qd.Vector([pressure, gradient[0], gradient[1], gradient[2]])


if __name__ == "__main__":
    gs.init(backend=gs.cpu, precision="64", seed=0, logging_level="warning")
    scene = gs.Scene(show_viewer=False)
    from genesis.engine.couplers.sap_coupler import RigidFEMContactHandler

    vertices = 0.002 * np.vstack((np.eye(3), np.zeros(3)))
    entity = SimpleNamespace(
        init_positions=torch.from_numpy(vertices),
        elems=np.array([[0, 1, 2, 3]]),
        _surface_tri_np=np.array([[0, 1, 2], [0, 1, 3], [1, 2, 3], [2, 0, 3]]),
    )
    handler = object.__new__(RigidFEMContactHandler)
    handler.rest_pressure_slope = 1.5e9
    handler._init_rest_boundary(SimpleNamespace(entities=[entity]))
    result = qd.field(gs.qd_vec4, shape=1)
    evaluate(handler, result)
    actual = result.to_numpy()[0]
    # The query starts 0.2 mm inside the x=0 face. Stretching x by two halves the spatial gradient.
    expected = [300000.0, 7.5e8, 0.0, 0.0]
    np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-5)
    print(json.dumps({"pressure_pa": actual[0], "world_gradient_pa_per_m": actual[1:].tolist(), "expected": expected}))
