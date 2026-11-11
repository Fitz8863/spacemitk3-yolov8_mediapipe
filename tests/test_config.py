import copy,json,tempfile,unittest
from pathlib import Path
from all_app.configuration import ROOT,load
class ConfigTests(unittest.TestCase):
 def check(self,cfg):
  with tempfile.NamedTemporaryFile(mode='w',suffix='.json') as f:
   json.dump(cfg,f);f.flush();return load(f.name)
 def test_current_camera_and_core_contract(self):
  c=load('config.json');self.assertEqual(c['camera']['device'],'/dev/video1');self.assertEqual(c['mediapi']['max_hands'],2)
 def test_rejects_core_migration_and_disabled_dualhand(self):
  original=json.loads((ROOT/'config.json').read_text())
  for name,core in [('yolov8n','9'),('yolov8s','10;12'),('mediapi','12')]:
   c=copy.deepcopy(original);c[name]['ep_affinity']=core
   with self.assertRaises(ValueError):self.check(c)
  c=copy.deepcopy(original);c['mediapi']['max_hands']=1
  with self.assertRaises(ValueError):self.check(c)
 def test_rejects_unbounded_or_synchronized_contract(self):
  c=json.loads((ROOT/'config.json').read_text());c['pipeline']['mode']='sync'
  with self.assertRaises(ValueError):self.check(c)
if __name__=='__main__':unittest.main()
