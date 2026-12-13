"""Keep u_i fixed; average first within each public Subject, then over S."""

from rcr.whoweave.ablation.shared_initialization import SharedInitializationAblation


class SubjectBalancedPooling(SharedInitializationAblation):
    def pool_person_features(self, x, local, member, owner, B, m, run, pick):
        refs = run["reference_detection_rows"][pick]
        slots = run["reference_subject_indices"][pick]
        if refs.shape[1] == 0:
            slots = slots.new_full(member.shape, -1)
        else:
            order = (refs < 0).float().argsort(dim=1, stable=True)[:, : member.shape[1]]
            slots = slots.gather(1, order)
        count = run.get("public_subject_counts", 1 + run["has_two_subjects"].long())[
            pick
        ]
        e = self.person_encoder(x) * member[owner][..., None]
        return subject_balanced_pool(
            self.person_pooling, e, local, member, slots, count, B, m
        )


def subject_balanced_pool(
    pool, e, local, member, slots, counts, B, m, *, nonempty=False
):
    """Empty roles contribute zero; the secondary control uses nonempty S."""
    z = e.new_zeros(B, m, 2 * e.shape[-1])
    present = counts.new_zeros(B)
    for s in range(2):
        mask = member & (slots == s)
        z = z + pool(e, local, mask, B, m)
        present += mask.any(1)
    denominator = present if nonempty else counts
    return z / denominator[:, None, None].clamp_min(1)
