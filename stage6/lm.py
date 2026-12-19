"""Run the two existing reference architectures from fresh random seeds."""
from stage5 import fit
from .world import SEEDS
if __name__=='__main__':
    fit.seeds=list(SEEDS)
    fit.main(fit.Path(fit.sys.argv[1]),'lm')
