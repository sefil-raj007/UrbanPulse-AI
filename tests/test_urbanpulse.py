import unittest
import numpy as np
from urbanpulse import ROUTES, distance, route_position, offset_km, fleet_snapshot, train_models, analyze

class UrbanPulseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models,cls.metrics=train_models()
        cls.frame=analyze(fleet_snapshot(),cls.models)
    def test_fleet_size(self):
        self.assertEqual(len(self.frame),24); self.assertEqual(self.frame.bus_id.nunique(),24)
    def test_reproducibility(self):
        self.assertTrue(fleet_snapshot().equals(fleet_snapshot()))
    def test_route_geometry(self):
        points=ROUTES['R01'][1]; p,remaining=route_position(points,.5)
        self.assertGreater(remaining,0); self.assertLess(offset_km(p,points),.001)
        self.assertAlmostEqual(distance(points[0],points[0]),0)
    def test_predictions(self):
        self.assertTrue(np.isfinite(self.frame.eta_minutes).all()); self.assertTrue((self.frame.eta_minutes>=0).all())
        self.assertTrue(self.frame.predicted_demand_pct.between(0,100).all())
    def test_alert_rules(self):
        frame=fleet_snapshot(); frame.loc[0,['traffic_index','deviation_km','occupancy_pct']]=[.9,.8,90]
        row=analyze(frame,self.models).iloc[0]
        self.assertEqual(row.congestion,'High'); self.assertTrue(row.route_deviation); self.assertTrue(row.overcrowded)
        self.assertIn('Route deviation',row.alert)
    def test_metrics(self):
        for m in self.metrics.values():
            self.assertTrue(all(np.isfinite(v) and v>=0 for v in m.values()))
    def test_scenario_changes(self):
        self.assertFalse(fleet_snapshot(hour=9).equals(fleet_snapshot(hour=14)))
    def test_invalid_time(self):
        with self.assertRaises(ValueError): fleet_snapshot(hour=24)

if __name__=='__main__': unittest.main()
