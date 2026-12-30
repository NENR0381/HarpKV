import unittest
from core import Request, Scheduler, Access, weighted_distances, historical_belady, HitPotential, InclusiveCache


class CoreTests(unittest.TestCase):
    def test_no_early_promotion_and_original_arrival(self):
        s = Scheduler()
        s.submit(Request('old','a',0,100,8),False)
        s.submit(Request('new','b',1,0,4),True)
        self.assertEqual(s.next_read(2).id,'old')
        self.assertEqual(s.next_compute(2,8).id,'new')
        self.assertIsNone(s.next_compute(2,8))
        s.restored('old')
        s.submit(Request('later','c',1.5,0,4),True)
        self.assertEqual(s.next_compute(2,8).id,'old')

    def test_hrrn_and_fit_skip(self):
        s=Scheduler()
        s.submit(Request('big','a',0,100,100),False)
        s.submit(Request('small','b',1,10,4),False)
        self.assertEqual(s.next_read(10).id,'small')
        s.restored('small')
        self.assertEqual(s.next_compute(10,4).id,'small')
        self.assertIn('a',s.protected_users)

    def test_weighted_unique_latest_sizes(self):
        events=[Access('a',10),Access('b',20),Access('b',30),Access('c',5),Access('a',12)]
        self.assertEqual(weighted_distances(events),[None,None,0,None,35])

    def test_equal_size_belady(self):
        events=[Access(u,1) for u in 'abcabc']
        self.assertEqual(historical_belady(events,2),[False,False,False,True,False,True])

    def test_historical_training_and_pruning(self):
        p=HitPotential(10,[10,20,40])
        p.hist['u']=[5,15,25,50]
        p.rates=[1,.8,.2,0]
        self.assertAlmostEqual(p.score('u',0),.5)
        p.bounds[100]=20
        self.assertAlmostEqual(p.score('u',100),.1)
        p.fit_history([Access(u,4,10) for u in 'abacabadabacaba'])
        before=(p.cutoff,list(p.rates),dict(p.bounds))
        p.score('a',1000)
        self.assertEqual(before,(p.cutoff,list(p.rates),dict(p.bounds)))

    def test_transactional_protection_and_persistence(self):
        p=HitPotential(10,[10,20]);c=InclusiveCache(10)
        c.admit('a',6,0,p)
        with self.assertRaises(BufferError): c.admit('b',6,0,p)
        self.assertEqual(set(c.resident),{'a'})
        c.persistence_complete('a', c.generation('a'))
        with self.assertRaises(BufferError): c.admit('b',6,0,p,{'a'})
        self.assertEqual(c.admit('b',6,0,p),['a'])
        self.assertLessEqual(sum(v[0] for v in c.resident.values()),10)

    def test_stale_persistence_cannot_evict_new_history(self):
        p=HitPotential(10,[10,20]);c=InclusiveCache(10)
        c.admit('a',6,0,p);old=c.generation('a')
        c.admit('a',7,1,p)
        self.assertFalse(c.persistence_complete('a',old))
        with self.assertRaises(BufferError):c.admit('b',6,0,p)
        self.assertTrue(c.persistence_complete('a',c.generation('a')))
        self.assertEqual(c.admit('b',6,0,p),['a'])


if __name__=='__main__': unittest.main()
