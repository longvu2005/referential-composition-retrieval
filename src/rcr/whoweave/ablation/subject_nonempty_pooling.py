"""Secondary control separating empty-role penalty from size balancing."""

from rcr.whoweave.ablation.subject_balanced_pooling import SubjectBalancedPooling


class SubjectNonemptyPooling(SubjectBalancedPooling):
    def pool_person_features(self, x, local, member, owner, B, m, run, pick):
        z = super().pool_person_features(x, local, member, owner, B, m, run, pick)
        slots = run["reference_subject_indices"][pick]
        refs = run["reference_detection_rows"][pick]
        present = sum(((slots == s) & (refs >= 0)).any(1) for s in range(2))
        count = run.get("public_subject_counts", 1 + run["has_two_subjects"].long())[
            pick
        ]
        return z * (count / present.clamp_min(1))[:, None, None]
