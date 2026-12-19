"""H18: only an explicit swap-loss pass can backpropagate into beta."""

from rcr.whoweave.ablation.joint_role_coefficient import JointRoleCoefficient


class SwapGradientRoleCoefficient(JointRoleCoefficient):
    def coefficient(self, swap):
        beta = self.role_coefficient
        return beta if swap or not self.training else beta.detach()
