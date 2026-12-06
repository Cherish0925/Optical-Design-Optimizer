"""The public focal command must deliver native states and derivative records."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


@pytest.mark.parametrize('linear_coordinates', [False, True])
def test_focal_command_preserves_native_objective_and_final_lens(tmp_path, linear_coordinates):
    root=Path(__file__).resolve().parents[1]
    lens=tmp_path/'analytic.json';lens.write_text('{}')
    command=tmp_path/'command.json'
    command.write_text(json.dumps([sys.executable,str(root/'tests/fixtures/optical_worker.py'),
                                   str(tmp_path/'worker')]))
    focal=tmp_path/'focal.json'
    focal.write_text(json.dumps({'variable_ids':['0','1'],'maps':[{
        'curvatures':[0.,-20.], 'thicknesses':[0.,0.], 'indices':[1.,1.5,1.],
        'curvature_slots':{'0':0}, 'thickness_slots':{}, 'pivot':0}]}))
    # An empty mapped group list exercises coordinate composition while the
    # analytic transport fixture retains its own unchanged objective.
    penalties=tmp_path/'penalties.json'
    penalties.write_text(json.dumps({'variable_ids':['0','1'],'groups':[]}))
    extra=[]
    if linear_coordinates:
        path=tmp_path/'coordinates.npz'
        np.savez(path,offset=np.zeros(2),scale=[.3,7.],factor=[[1.,.4],[0.,1.]],
                 variable_ids=['0','1'])
        extra=['--coordinates',str(path),'--final-value-source','merit_file']
    output=tmp_path/'result'
    subprocess.run([sys.executable,str(root/'experiments/paired_retracted.py'),
        '--command-file',str(command),'--lens',str(lens),'--output',str(output),
        '--focal-map',str(focal),'--penalties',str(penalties),
        '--iterations','80','--jacobian-policy','secant','--half-step-trial',*extra],
        env={**os.environ,'PYTHONPATH':str(root/'src')},check=True,
        capture_output=True,text=True,timeout=30)
    report=json.loads((output/'comparison.json').read_text())
    assert report['status']=='finished'
    assert report['final_residual_value_source']==('merit_file' if linear_coordinates else 'api')
    np.testing.assert_allclose(report['independent']['x'],[2.,-1.],atol=2e-7)
    saved=json.loads(Path(report['independent_lens']['path']).read_text())
    np.testing.assert_array_equal(saved,report['independent']['x'])
    assert not np.allclose(saved,report['independent']['coordinate_x'])
    initial=np.load(output/'initial-model.npz')
    np.testing.assert_allclose(initial['x'],[0.,0.],atol=1e-15)
    np.testing.assert_allclose(initial['jacobian'],np.diag([1.,2.]),rtol=1e-7,atol=1e-7)
    if linear_coordinates:
        native_basis=np.array([.3,7.])[:,None]*np.linalg.inv([[1.,.4],[0.,1.]])
        np.testing.assert_allclose(initial['coordinate_native_derivative'],native_basis,
                                   rtol=1e-12,atol=1e-14)
    assert len(list((tmp_path/'worker').glob('*/reference-called')))==1
