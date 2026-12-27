"""Experiment S: synthetic institutions."""
from . import config, experiment, gen, readers


class Synthetic:
    def __init__(self, tag, seed, log, smoke=0):
        self.tag, self.seed, self.log, self.smoke = tag, seed, log, smoke
        self.units = {'institution': lambda i: i}

    def load(self, split):
        items = gen.generate(split, self.smoke or config.SPLITS[split], self.tag, self.seed)
        obs = readers.observe(items, self.tag, split, self.log)
        return obs, experiment.truth(self.tag, split)

    def extra(self, results, predictions, counts, truth):
        results['experiment'] = f'S (synthetic institutions, seed {self.seed})'
        results['seed'] = self.seed
