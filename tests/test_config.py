import copy,json,tempfile,unittest
from pathlib import Path
from all_app.configuration import ROOT,load,source_type,stream_for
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
 def test_dual_stream_routes_and_resolved_video(self):
  c=load('config.json')
  self.assertEqual([s['name'] for s in c['streams']],['camera','video'])
  self.assertEqual([s['type'] for s in c['streams']],['camera','file'])
  self.assertEqual(c['routes'],{'mediapi':'camera','yolov8n':'video','yolov8s':'video'})
  self.assertEqual(c['camera']['device'],'/dev/video1')
  self.assertTrue(Path(stream_for(c,'yolov8n')['source']).is_absolute())
  self.assertTrue(Path(stream_for(c,'yolov8n')['source']).is_file())
  self.assertEqual(source_type('/dev/video1'),'camera')
  self.assertEqual(source_type('clip.mp4'),'file')

 def test_rejects_wrong_route_or_missing_video(self):
  original=json.loads((ROOT/'config.json').read_text())
  for mutate in (
   lambda c: c['routes'].__setitem__('mediapi','video'),
   lambda c: c['streams'][1].__setitem__('source','missing.mp4'),
  ):
   c=copy.deepcopy(original);mutate(c)
   with self.assertRaises(ValueError):self.check(c)

 def test_rejects_unbounded_or_synchronized_contract(self):
  c=json.loads((ROOT/'config.json').read_text());c['pipeline']['mode']='sync'
  with self.assertRaises(ValueError):self.check(c)
if __name__=='__main__':unittest.main()
