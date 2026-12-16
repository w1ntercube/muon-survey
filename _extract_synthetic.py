import json

# 直接从已保存的结果提取报告数字。
R = json.load(open(r'results/muon_synthetic.json', encoding='utf-8'))
print('== newtonschulz ==')
for r in R['newtonschulz']:
    # 这五组记录均有 inner <= nuclear。
    align = 1 - r['rel_err']
    fro_ratio = r['fro_norm'] / r['fro_ideal']
    print(f"{r['shape']:>9s} cond={r['cond']:>7.1f} sv=[{r['sv_min_after']:.4f},{r['sv_max_after']:.4f}] align={align:.4f} fro_ratio={fro_ratio:.3f}")
print()
print('== illcond_sweep (steps to 1e-6, cap 5000) ==')
for a, row in R['illcond_sweep'].items():
    print(f'alpha={a:>4s}:', row)
print()
print('== quadratic_rotated final ==')
for a, row in R['quadratic_rotated']['final'].items():
    print(f'decay={a:>4s}:', {k: f'{v:.3e}' for k, v in row.items()})
print()
print('== lowrank final ==')
print({k: f'{v:.3e}' for k, v in R['lowrank']['final'].items()})
