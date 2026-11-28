import numpy as np
import pandas as pd
import pytest
import torch

from src.analysis.restoration_comparison import paired_image_ci, vp_to_awgn, record_filename


def test_whole_image_records_cannot_overwrite_other_images():
    names = {record_filename(image,None,1.,t,0,20000000)
             for image in ['IDRiD_55','IDRiD_56'] for t in [0,77,318]}
    assert len(names)==6


def test_gain_correction_preserves_exact_awgn_without_clipping():
    clean=torch.tensor([[-1.,.25,1.]])
    noise=torch.tensor([[-3.,0.,4.]])
    alpha=.25
    observed=np.sqrt(alpha)*clean+np.sqrt(1-alpha)*noise
    corrected,sigma=vp_to_awgn(observed,alpha)
    assert torch.allclose(corrected,clean+sigma*noise)
    assert corrected.min() < -1 and corrected.max() > 1


def test_paired_interval_uses_equal_image_weight_despite_unequal_lesions():
    records=[]
    for image,n,value in [('A',1,2.),('B',9,0.)]:
        for _ in range(n):
            records.extend([dict(image_id=image,method='m',metric=value),
                            dict(image_id=image,method='r',metric=0.)])
    result=paired_image_ci(pd.DataFrame(records),'metric','m','r')
    assert result['mean_difference']==1. # pooled lesion mean would be .2
    assert result['n_images']==2


def test_incomplete_image_pairs_fail_instead_of_dropping_images():
    frame=pd.DataFrame([dict(image_id='A',method='m',metric=1.),
                        dict(image_id='A',method='r',metric=0.),
                        dict(image_id='B',method='m',metric=2.)])
    with pytest.raises(ValueError,match='Incomplete'):
        paired_image_ci(frame,'metric','m','r')
