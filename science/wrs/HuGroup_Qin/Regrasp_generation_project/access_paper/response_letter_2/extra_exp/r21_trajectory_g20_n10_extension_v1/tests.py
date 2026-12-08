import unittest
from .prepare import select
class Tests(unittest.TestCase):
 def test_selection_is_deterministic_and_excludes_reverse_and_calibration(self):
  qs=[(i,dict(i=i,j=i+100)) for i in range(30)]+[(50,dict(i=101,j=1))]
  ex=[dict(pair_id=0,i=0,j=100),dict(pair_id=1,i=1,j=101)]
  a=select(qs,ex,42);self.assertEqual(a,select(qs,ex,42));self.assertEqual(len(a),5)
  self.assertFalse({0,1,50}&{x['pair_id'] for x in a})
 def test_insufficient_pool_does_not_silently_duplicate(self):
  with self.assertRaises(AssertionError):select([(0,dict(i=0,j=1))],[],42)
if __name__=='__main__':unittest.main()
