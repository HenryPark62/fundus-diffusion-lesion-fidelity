"""Analytic estimands and repeated-observation safeguards for the main analysis."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from analyze_main_evaluation import auc_delta, contrast_stats, ci, matrices, paired


def test_affine_response_and_common_mode_noise_cancel():
    x=np.array([.1,.2,.3]);common=np.array([-3.,1.,2.,4.])
    y=.25*x[:,None]+common[None,:]
    s=contrast_stats(x,y)
    assert s['S']==pytest.approx(.25)
    assert s['Rdiff']==pytest.approx(.25)
    assert s['L']==pytest.approx(.25)
    assert s['Udiff']==pytest.approx(0,abs=1e-12)
    assert s['SD_low']>1


def test_variance_is_sample_sd_of_matched_difference():
    x=np.array([.1,.2,.3]);slopes=np.array([-.5,.25,1,2.])
    s=contrast_stats(x,x[:,None]*slopes)
    assert s['Udiff']==pytest.approx(slopes.std(ddof=1))
    assert s['S']==pytest.approx(slopes.mean())
    assert not contrast_stats([0,1e-6,2e-6],np.ones((3,3)))['eligible']


def test_deterministic_single_draw_is_explicit():
    assert contrast_stats([.1,.2,.3],np.array([[.1],[.2],[.3]]),True)['Udiff']==0
    with pytest.raises(AssertionError):
        contrast_stats([.1,.2,.3],np.array([[.1],[.2],[.3]]))


def test_auc_uses_sorted_logsnr_and_preaveraged_psnr():
    assert auc_delta([30,15],[30,22.5],[2,0])==pytest.approx(.125)
    assert np.isnan(auc_delta([0,15],[30,22.5],[2,0]))


def test_missing_reverse_pair_cannot_silently_average():
    rows=[{'lambda':l,'reverse_seed':20000000+r,'input_contrast':l,'output_contrast':l}
          for l in [.5,1,1.5] for r in range(3)]
    with pytest.raises(AssertionError):matrices(pd.DataFrame(rows[:-1]))


def test_capacity_comparison_uses_paired_images_only():
    d=pd.DataFrame([dict(image_id='one',model='A32',t=318,S=1),
                    dict(image_id='one',model='A64',t=318,S=2),
                    dict(image_id='two',model='A64',t=318,S=100)])
    result=paired(d,'model','A64','A32',['t'],['S'])[0]
    assert result['n']==1 and result['missing']==1 and result['mean']==1


def test_bootstrap_constant_endpoint():
    result=ci(np.repeat(2.,14))
    assert result['ci95']==[2.,2.] and result['ci_family3']==[2.,2.]
