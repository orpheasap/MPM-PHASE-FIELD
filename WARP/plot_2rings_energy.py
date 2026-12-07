# %%
# Energy history of the two-ring collision: kinetic, elastic and total energy against time.
#
# Reads `energy_history_contact.csv`, written by `2RingCollision.py`. Run it from WARP/ after the
# driver:   python plot_2rings_energy.py
# It writes `energy_history_contact.png` and then shows the figure.
# Energies are per unit out-of-plane thickness (J/m); time is plotted in ms.
import numpy as np
import matplotlib.pyplot as plt

CSV = 'energy_history_contact.csv'
PNG = 'energy_history_contact.png'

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
