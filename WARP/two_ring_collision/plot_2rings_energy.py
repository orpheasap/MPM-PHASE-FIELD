# %%
# Energy history of the two-ring collision: kinetic, elastic and total energy against time.
#
# Reads `results/energy_history_contact.csv`, written by `2RingCollision.py`. Run it after the
# driver:   python plot_2rings_energy.py
# It writes `figures/energy_history_contact.png` and then shows the figure.
# Energies are per unit out-of-plane thickness (J/m); time is plotted in ms.
# --- Case-folder bootstrap (docs/adr/0003): put the sub-project root on sys.path so `src` imports,
#     and make this case folder the working directory so outputs land here from wherever it is run.
import os, sys
_CASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_CASE_DIR))
os.chdir(_CASE_DIR)
os.makedirs('results', exist_ok=True)
os.makedirs('figures', exist_ok=True)
# ---------------------------------------------------------------------------------------------------

import numpy as np
import matplotlib.pyplot as plt

CSV = 'results/energy_history_contact.csv'
PNG = 'figures/energy_history_contact.png'

data = np.genfromtxt(CSV, delimiter=',', names=True)
t_ms  = data['time_us'] * 1e-3
E_kin = data['kinetic_J_per_m']
E_el  = data['elastic_J_per_m']
E_tot = data['total_J_per_m']

drift = (E_tot[-1] - E_tot[0]) / E_kin[0]

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(t_ms, E_kin, label=r'$E_\mathrm{kin}$', color='tab:blue', lw=1.8)
ax.plot(t_ms, E_el,  label=r'$E_\mathrm{el}$',  color='tab:orange', lw=1.8)
ax.plot(t_ms, E_tot, label=r'$E_\mathrm{tot}$', color='black', lw=2.0)
ax.set_xlabel('time (ms)')
ax.set_ylabel('energy (J/m)')
ax.set_title('Two-ring collision — energy history', fontweight='bold')
ax.set_xlim(t_ms[0], t_ms[-1])
ax.set_ylim(bottom=0.0)
ax.grid(True, alpha=0.3)
ax.legend(loc='center right')
ax.text(0.02, 0.04, f'total-energy drift at end: {drift*100:+.2f} % of $E_\\mathrm{{kin}}(0)$',
        transform=ax.transAxes, fontsize=10)
plt.tight_layout()
fig.savefig(PNG, dpi=150)
print(f"Saved {PNG}  ({len(t_ms)} snapshots, t = {t_ms[0]:.3f}–{t_ms[-1]:.3f} ms, "
      f"drift {drift*100:+.2f} %)")
plt.show()
