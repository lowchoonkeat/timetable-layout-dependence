"""Iteration 5: read every development image with layout_auto's lines (image-only, cached in CACHE/auto_i5)."""
import time

from stairauto import auto_obs, config, r2data, realpages, stress


def log(*a):
    print(f'[{time.strftime("%H:%M:%S")}]', *a, flush=True)


def dsu_items(conditions):
    d = config.CACHE / 'ext_dsu' / 'images'
    ext = {'jpeg40': 'jpg', 'lowres': 'jpg'}
    return [(p, 0, c, str(d / f'{p:03d}_0_{c}.{ext.get(c, "png")}'))
            for p in (*range(21), *range(100, 104)) for c in conditions]


def pools(data):
    """pool name -> items. dev2 = dev + T1 pages of school 1; dsu = all 25 pages of school 2."""
    both = lambda f: f('dev') + f('T1')
    return {'dsu': dsu_items(config.CONDITIONS), 'dsu_stress': dsu_items(stress.CONDITIONS),
            'dev2': both(lambda n: realpages.render(data.pages(n), n, r2data.TAG)),
            'dev2_stress': both(lambda n: stress.render(data.pages(n), n)),
            'cal': realpages.render(data.pages('cal'), 'cal', r2data.TAG)}


def main():
    data = r2data.Data(log)
    for name, items in pools(data).items():
        log(name, len(items), 'images')
        auto_obs.observe(items, name, log)
    log('done')


if __name__ == '__main__':
    main()
