"""Tables A7 (LED native inputs) and A8 (grading proxy) as LaTeX, from the saved analysis files.

TABLE_DIR/table_a8_grading.tex     grading proxy, eight planned conditions + post hoc t = 0
TABLE_DIR/table_a7_led_native.tex  LED native-input evaluation by severity (14-image cohort)
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GRADING = ROOT / 'outputs/grader_proxy/analysis/grader_proxy.json'
AMEND = ROOT / 'outputs/grader_proxy/analysis/amendment_01.json'
NATIVE = ROOT / 'outputs/led_native/analysis/led_native_results.json'
import sys  # noqa: E402
sys.path.insert(0, str(ROOT))
from src.utils.paths import TABLE_DIR as OUT  # noqa: E402


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def est(v):
    return v['estimate'] if 'estimate' in v else v['mean']


def pct(v):
    lo, hi = v['ci95']
    return f"{100 * est(v):.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


def num(v, k=3):
    lo, hi = v['ci95']
    return f"{est(v):.{k}f} [{lo:.{k}f}, {hi:.{k}f}]"


def grading_table():
    g = read(GRADING)['recon_vs_input']
    a = read(AMEND)['results']
    rows = []
    for sampler, label in [('ddpm', 'DDPM'), ('ddim_eta0', 'DDIM, $\\eta=0$')]:
        t0a, t0s = a[f'{sampler}/all'], a[f'{sampler}/se']
        rows.append(f"{label} & 0$^\\dagger$ & {pct(t0a['a_grade_change_rate_t0'])} & {pct(t0s['a_grade_change_rate_t0'])} "
                    f"& -- & {num(t0a['c_mean_abs_dE_t0'])} & -- & -- \\\\")
        for t in (77, 132, 318, 700):
            c = g[f'{sampler}_t{t}']
            al, se, no = c['all'], c['se'], c['non_se']
            rows.append(f"{label} & {t} & {pct(al['grade_changed'])} & {pct(se['grade_changed'])} "
                        f"& {pct(al['referable_call_flip'])} & {num(al['abs_expected_change'])} "
                        f"& {num(se['signed_expected_change'])} & {num(no['signed_expected_change'])} \\\\")
        if sampler == 'ddpm':
            rows.append('\\midrule')
    return '\n'.join([
        '\\begin{table*}[!t]',
        '\\centering\\small',
        '\\caption{Automated grading proxy: change between the grader\'s output on each input and on its A64 reconstruction, '
        'with descriptive 95\\% image-bootstrap intervals (20,000 resamples). Grade change is the percentage of images whose '
        'most probable grade differed; the referable call is grade two or higher; $\\Delta E$ is the change in expected grade '
        'computed from the class probabilities. All columns use 81 IDRiD images except SE (40 soft-exudate images) and '
        'non-SE (41). The planned primary measure is DDPM grade change at time 318. $^\\dagger$Post hoc time-zero reference, '
        'added after interim results; time-zero reconstructions are shared by the two samplers.}',
        '\\label{tab:grading}',
        '\\begin{adjustbox}{max width=\\linewidth}',
        '\\begin{tabular}{llllllll}',
        '\\toprule',
        'Sampler & Time & Grade change, all (\\%) & Grade change, SE (\\%) & Referable flip, all (\\%) '
        '& $|\\Delta E|$, all & $\\Delta E$, SE & $\\Delta E$, non-SE \\\\',
        '\\midrule',
        *rows,
        '\\bottomrule',
        '\\end{tabular}',
        '\\end{adjustbox}',
        '\\end{table*}',
        '',
    ])


def led_table():
    p = read(NATIVE)['P14']
    names = ['None', 'Blur', 'Illumination, blur', 'Illumination, spots, blur']
    rows = []
    for s in range(4):
        b, r = p['by_severity'][str(s)], p['native_reference'][str(s)]
        if s == 0:
            ref = f"{num(r['output_fov_psnr'], 2)} & -- & --"
        else:
            ref = f"{num(r['output_fov_psnr'], 2)} & {num(r['input_fov_psnr'], 2)} & {num(r['psnr_gain'], 2)}"
        rows.append(f"{s} & {names[s]} & {num(b['S'], 4)} & {num(b['S_in'], 4)} & {num(b['S_restore'], 4)} "
                    f"& {num(b['Udiff'], 4)} & {ref} \\\\")
    return '\n'.join([
        '\\begin{table*}[!t]',
        '\\centering\\small',
        '\\caption{LED with native inputs on the 14-image official-test cohort, by native degradation severity, with '
        'descriptive 95\\% image-bootstrap intervals (20,000 resamples). $S$ is output sensitivity, $S_{\\mathrm{in}}$ the '
        'sensitivity of the degraded input, and $U_{\\mathrm{diff}}$ the variability across native seeds. Peak '
        'signal-to-noise ratios (PSNR, decibels) compare the whole fundus with the clean image at the original contrast; at '
        'severity zero the input is the clean image. The planned native-task check required a positive lower bound for '
        'the gain at severity three.}',
        '\\label{tab:lednative}',
        '\\begin{adjustbox}{max width=\\linewidth}',
        '\\begin{tabular}{lllllllll}',
        '\\toprule',
        'Severity & Degradation & $S$ & $S_{\\mathrm{in}}$ & $S-S_{\\mathrm{in}}$ & $U_{\\mathrm{diff}}$ '
        '& Output PSNR & Input PSNR & PSNR gain \\\\',
        '\\midrule',
        *rows,
        '\\bottomrule',
        '\\end{tabular}',
        '\\end{adjustbox}',
        '\\end{table*}',
        '',
    ])


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    for name, text in [('table_a8_grading.tex', grading_table()), ('table_a7_led_native.tex', led_table())]:
        (OUT / name).write_text(text, encoding='utf-8', newline='\n')
        print('wrote', OUT / name)
