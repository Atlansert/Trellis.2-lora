"""Reject accidentally using legacy Shape normalization for a newly trained adapter."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('shape_recipe', Path(__file__).resolve().parents[1]/'infer_package/scripts/shape_adapter_recipe.py')
module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
resolve = module.resolve_shape_recipe


class ShapeRecipeTests(unittest.TestCase):
    def test_new_adapter_requires_matching_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'adapter.pt'; path.write_bytes(b'weights')
            with self.assertRaisesRegex(ValueError, 'exact training config'):
                resolve(tmp, str(path))

    def test_rank_and_norm_come_from_training_not_legacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)/'run'; (run/'ckpts').mkdir(parents=True)
            weight=run/'ckpts/denoiser_step0002500.pt'; weight.write_bytes(b'weights')
            cfg={'lora':{'rank':8,'alpha':8},'dataset':{'args':{'resolution':1024,
                 'normalization':{'mean':[.7]*32,'std':[5.]*32}}}}
            (run/'config.json').write_text(json.dumps(cfg))
            recipe=resolve(tmp,str(weight))
            self.assertEqual(recipe['rank'],8)
            self.assertEqual(recipe['normalization'],cfg['dataset']['args']['normalization'])
            cfg['dataset']['args']['normalization']['std'][0]=0
            (run/'config.json').write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError,'positive std'): resolve(tmp,str(weight))

    def test_default_legacy_and_disabled_official(self):
        root=Path(__file__).resolve().parents[1]/'infer_package'
        self.assertEqual(resolve(root)['rank'],16)
        recipe=resolve(root,'')
        self.assertIsNone(recipe['weight'])
        self.assertAlmostEqual(recipe['normalization']['mean'][0],.781296)


if __name__=='__main__':unittest.main()
