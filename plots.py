# ---------- Energy spectrum ----------
state_index = np.arange(1, 2*N + 1)
plt.figure(figsize=(6, 4))
plt.plot(state_index[:N], E[:N], "o", color="tab:blue", label="Filled (below $E_F$)")
plt.plot(state_index[N:], E[N:], "o", mfc="none", color="tab:blue", label="Empty (above $E_F$)")
plt.axhline(0, color="r", linestyle="--", label="$E = 0$ (Fermi energy)")
plt.xlabel("State index")
plt.ylabel("Energy $E$")
plt.title(f"{boundary_condition.upper()}, $N={N}$, $t_1={t1}$, $t_2={t2}$")
plt.legend()
plt.tight_layout()
plt.savefig("energy_spectrum.png")
plt.show()


# ---------- Wavefunctions of the two states closest to zero energy ----------
closest = np.argsort(np.abs(E))[:2]        # indices of the two states nearest E = 0

fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
for ax, i in zip(axes, closest):
    ax.bar(sites, np.abs(psi[:, i])**2, color="k")
    ax.set_title(f"$E = {E[i]:.2e}$")
    ax.set_xlabel("Site index $i$")
axes[0].set_ylabel(r"$|\psi_i|^2$")
fig.suptitle(f"{boundary_condition.upper()}, $N={N}$, $t_1={t1}$, $t_2={t2}$")
fig.tight_layout()
plt.savefig("wavefunctions.png")
plt.show()



# ---------- Phase diagram: bulk gap against t1/t2 (PBC) ----------
N_pbc = 50                                 # even, so k = pi is sampled and the gap can close
gap = [2*np.min(np.abs(Numerical_energy_spectrum(N_pbc, r*t2, t2, "pbc"))) for r in ratios]

plt.figure(figsize=(6, 4))
plt.plot(ratios, gap, "k", label="Numerical (PBC)")
plt.plot(ratios, 2*np.abs(ratios - 1)*t2, "r--", label=r"$2|t_1 - t_2|$")
plt.axvline(1, color="grey", linestyle="-.", linewidth=0.5)
plt.xlabel("$t_1/t_2$")
plt.ylabel("Energy gap")
plt.legend()
plt.tight_layout()
plt.savefig("phase_diagram.png")
plt.show()
