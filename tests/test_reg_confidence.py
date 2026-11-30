"""配准可信度与“下一张需要检查的”队列（cfos.core.reg_confidence）。"""
import unittest
from types import SimpleNamespace

from cfos.core import reg_confidence as RC
from cfos.core.registration import Registration


def reg(nmi=0.5, dice=0.97, deep=True, warnings=(), reviewed=False):
    metrics = {"after": {"dice": dice}, "deep": {"accepted": deep}}
    if reviewed:
        metrics["reviewed"] = True
    return Registration(plane=[0.0] * 9, nonlinear=True, warnings=list(warnings),
                        initialization={"score": nmi}, metrics=metrics)


class ConfidenceTest(unittest.TestCase):
    def test_good_slice_scores_high(self):
        c = RC.section_confidence(reg(), (0.5, 0.01))
        self.assertEqual(c["score"], 100)
        self.assertEqual(c["reasons"], [])

    def test_each_signal_lowers_score(self):
        base = (0.5, 0.01)
        self.assertLess(RC.section_confidence(reg(nmi=0.45), base)["score"], RC.CHECK_BELOW)
        self.assertLess(RC.section_confidence(reg(dice=0.80), base)["score"], RC.CHECK_BELOW)
        self.assertLess(RC.section_confidence(reg(warnings=["联合定位挪动了前后位置"]), base)["score"], RC.CHECK_BELOW)
        self.assertLess(RC.section_confidence(reg(), base, {"cFos": 12.0})["score"], RC.CHECK_BELOW)
        # 深部贴合没通过只是轻微扣分，单独不进入队列
        self.assertGreaterEqual(RC.section_confidence(reg(deep=False), base)["score"], RC.CHECK_BELOW)

    def test_baseline_needs_four_slices(self):
        self.assertEqual(RC.nmi_baseline([reg(), reg(), reg()]), {})
        base = RC.nmi_baseline([reg(0.50), reg(0.52), reg(0.48), reg(0.51)])
        self.assertEqual(set(base), {Registration().fit_atlas})
        self.assertAlmostEqual(base[Registration().fit_atlas][0], 0.505, places=3)

    def test_queue_order_and_reviewed(self):
        conf = {("a", "S1"): {"score": 60, "reasons": [], "reviewed": False},
                ("a", "S2"): {"score": 30, "reasons": [], "reviewed": False},
                ("b", "S1"): {"score": 10, "reasons": [], "reviewed": True},
                ("b", "S2"): {"score": 95, "reasons": [], "reviewed": False}}
        self.assertEqual(RC.review_queue(conf), [("a", "S2"), ("a", "S1")])

    def test_project_confidence_and_mark_reviewed(self):
        regs = [reg(0.50), reg(0.51), reg(0.49), reg(0.50), reg(0.30)]
        secs = [SimpleNamespace(name=f"S{i}", enabled=True, registration=r.to_dict()) for i, r in enumerate(regs)]
        secs.append(SimpleNamespace(name="off", enabled=False, registration=reg().to_dict()))
        secs.append(SimpleNamespace(name="none", enabled=True, registration={}))
        project = SimpleNamespace(images=[SimpleNamespace(key="img", sections=secs)])
        conf = RC.project_confidence(project, include_quality=False)
        self.assertEqual(set(conf), {("img", f"S{i}") for i in range(5)})
        self.assertEqual(RC.review_queue(conf), [("img", "S4")])
        r = Registration.from_dict(secs[4].registration)
        RC.mark_reviewed(r)
        secs[4].registration = r.to_dict()
        self.assertEqual(RC.review_queue(RC.project_confidence(project, include_quality=False)), [])


if __name__ == "__main__":
    unittest.main()
