"""Real Shape dataset contract: exact view coverage, preprocessing and fatal target errors."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd
from PIL import Image
import torch

from trellis2.datasets.structured_latent_shape_views import ImageConditionedSLatShapeViews
from trellis2.utils.image_preprocessing import prepare_condition_image


class ShapeViewTests(unittest.TestCase):
    def fixture(self, tmp):
        root=Path(tmp); latent=root/'latent'; render=root/'render'
        latent.mkdir();render.mkdir()
        rows=[]
        for sha in ['a','b']:
            rows.append(dict(sha256=sha,aesthetic_score=5.5,cond_rendered=True,shape_latent_encoded=True,shape_latent_tokens=3))
            np.savez(latent/f'{sha}.npz',coords=np.array([[1,2,3],[2,3,4],[3,4,5]],dtype=np.uint8),feats=np.ones((3,32),dtype=np.float32)*3)
            directory=render/sha;directory.mkdir()
            frames=[]
            for view in range(8):
                rgba=np.zeros((18,26,4),dtype=np.uint8)
                rgba[5:13,3:23]=[30+view*20,80,110,255]
                image=directory/f'{view}.png';Image.fromarray(rgba).save(image)
                frames.append({'file_path':image.name})
            (directory/'transforms.json').write_text(json.dumps({'frames':frames}))
        for directory in [root,latent,render]:pd.DataFrame(rows).to_csv(directory/'metadata.csv',index=False)
        roots=json.dumps({'data':dict(base=str(root),shape_latent=str(latent),render_cond=str(render))})
        kwargs=dict(resolution=1024,image_size=32,expected_objects=2,expected_views=8,max_tokens=3,
                    normalization={'mean':[1]*32,'std':[2]*32},preprocess_config={'require_informative_alpha':True})
        return roots,kwargs

    def test_all_views_and_inference_pixels(self):
        with tempfile.TemporaryDirectory() as tmp:
            roots,kwargs=self.fixture(tmp);dataset=ImageConditionedSLatShapeViews(roots,**kwargs)
            self.assertEqual(dataset.object_count,2);self.assertEqual(len(dataset),16)
            self.assertEqual([sha for _,sha in dataset.instances].count('a'),8)
            self.assertEqual(len(set(dataset.frame_paths)),16)
            sample=dataset[3]
            with Image.open(dataset.frame_paths[3]) as image:
                expected=prepare_condition_image(image,require_informative_alpha=True).resize((32,32),Image.Resampling.LANCZOS)
            pixels=torch.from_numpy(np.array(expected,copy=True)).permute(2,0,1).float()/255
            self.assertTrue(torch.equal(sample['cond'],pixels));self.assertTrue(torch.equal(sample['feats'],torch.ones(3,32)))
            batch=dataset.collate_fn([dataset[0],dataset[8]])
            self.assertEqual(tuple(batch['x_0'].shape),(2,32))
            self.assertEqual(tuple(batch['cond'].shape),(2,3,32,32))

    def test_token_filter_cannot_silently_remove_objects(self):
        with tempfile.TemporaryDirectory() as tmp:
            roots,kwargs=self.fixture(tmp);kwargs['max_tokens']=2
            with self.assertRaisesRegex(ValueError,'Expected 2 unique objects'):
                ImageConditionedSLatShapeViews(roots,**kwargs)

    def test_corrupt_target_raises_without_random_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            roots,kwargs=self.fixture(tmp);dataset=ImageConditionedSLatShapeViews(roots,**kwargs)
            (Path(tmp)/'latent/a.npz').write_bytes(b'corrupt')
            with self.assertRaises(ValueError):dataset[0]


if __name__=='__main__':unittest.main()
