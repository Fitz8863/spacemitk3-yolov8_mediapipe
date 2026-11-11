import unittest
from all_app.acceptance import cpu_set,ep_activity,dual_hand_coverage
class AcceptanceTests(unittest.TestCase):
 def worker(self,mask,ticks,start=1):return dict(allowed=mask,ticks=ticks,starttime=start,cpu=8)
 def test_cpu_ranges_and_host_threads(self):
  self.assertEqual(cpu_set('0-3,6,8-9'),{0,1,2,3,6,8,9})
  before={'1':self.worker('0-7',10),'2':self.worker('8',10)}
  after={'1':self.worker('0-7',100),'2':self.worker('8',20)}
  self.assertTrue(ep_activity(before,after,[8])['binding_verified'])
 def test_new_off_core_worker_invalidates_binding(self):
  a={'1':self.worker('8',10)};b={'1':self.worker('8',20),'2':self.worker('12',1,3)}
  r=ep_activity(a,b,[8]);self.assertFalse(r['binding_verified'])
  self.assertEqual(r['unexpected_active_threads'][0]['tid'],2)
 def test_broad_masks_cannot_hide_other_core_activity(self):
  a={'1':self.worker('8',10),'2':self.worker('8-15',0)}
  b={'1':self.worker('8',20),'2':self.worker('8-15',1)}
  self.assertFalse(ep_activity(a,b,[8])['binding_verified'])
 def test_reused_tid_is_new_activity(self):
  a={'1':self.worker('8',100,1)};b={'1':self.worker('12',1,2)}
  self.assertFalse(ep_activity(a,b,[8])['binding_verified'])
 def test_each_requested_core_must_be_observed(self):
  self.assertFalse(ep_activity({}, {'1':self.worker('9',4)},[9,10])['binding_verified'])
 def test_dual_hand_enabled_is_not_dual_hand_evidence(self):
  self.assertFalse(dual_hand_coverage([{'objects':0}]*100)['passed'])
  self.assertFalse(dual_hand_coverage([{'objects':1}]*100)['passed'])
  self.assertFalse(dual_hand_coverage([])['passed'])
 def test_dual_hand_coverage_threshold(self):
  self.assertTrue(dual_hand_coverage([{'objects':2}]*90+[{'objects':1}]*10)['passed'])
  self.assertFalse(dual_hand_coverage([{'objects':2}]*89+[{'objects':1}]*11)['passed'])
if __name__=='__main__':unittest.main()
