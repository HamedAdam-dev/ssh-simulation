import numpy as np
import matplotlib.pyplot as plt


def ket(n, alpha, N):
    cell = np.zeros((N, 1)); cell[n % N] = 1
    site = np.array([[1], [0]]) if alpha == "A" else np.array([[0], [1]])
    return np.kron(cell, site)

def ssh_Hamiltonian(N, t1, t2, boundary_condition="obc"):
    H = np.zeros((2*N, 2*N))
    for n in range(N):
        hopping_inside_each_cell = t1 * ket(n, "B", N) @ ket(n, "A", N).conj().T
        H += hopping_inside_each_cell + hopping_inside_each_cell.conj().T
    n_inter = N if boundary_condition == "pbc" else N - 1
    for n in range(n_inter):
        hopping_between_neighbouring_cells = t2 * ket(n+1, "A", N) @ ket(n, "B", N).conj().T
        H += hopping_between_neighbouring_cells + hopping_between_neighbouring_cells.conj().T
    return H


def eigenvalue_solver(Matrix):
    eigenvalues, eigenvectors = np.linalg.eigh(Matrix)
    return eigenvalues, eigenvectors

def Numerical_energy_spectrum(N, t1, t2, boundary_condition): return eigenvalue_solver(ssh_Hamiltonian(N, t1, t2, boundary_condition))[0]


def Hermitian_checker(Matrix): return np.allclose(Matrix, Matrix.conj().T)

def chiral_operator(N): return np.diag(np.tile([1, -1], N))

def has_chiral_symmetry(H):
    G = chiral_operator(H.shape[0] // 2)
    return np.allclose(G @ H @ G, -H)

def add_staggered_potential(H, m): return H + m * chiral_operator(H.shape[0] // 2)


def spectrum_error(N, t1, t2, tol=1e-10):
    max_error = np.max(np.abs(Analytical_energy_spectrum(N, t1, t2) - Numerical_energy_spectrum(N, t1, t2, "pbc")))
    return max_error, max_error < tol

def dimer_limits_test(N=20, t=1.0):
    E1 = Numerical_energy_spectrum(N, t, 0.0, "obc")
    E2 = Numerical_energy_spectrum(N, 0.0, t, "obc")
    E3 = Numerical_energy_spectrum(N, 0.0, t, "pbc")
    test1 = np.allclose(np.abs(E1), t)
    test2 = np.sum(np.isclose(E2, 0)) == 2 and np.sum(np.isclose(np.abs(E2), t)) == 2*N - 2
    test3 = np.allclose(np.abs(E3), t)
    return test1 and test2 and test3

def winding_number(t1, t2, n_k=1001):
    k = np.linspace(0, 2*np.pi, n_k)
    h = t1 + t2*np.exp(1j*k)
    dlnh = np.log(h[1:] / h[:-1])
    return (np.sum(dlnh) / (2*np.pi*1j)).real

def test_winding_number(): return np.isclose(winding_number(0.5, 1.0), 1) and np.isclose(winding_number(1.5, 1.0), 0)

def edge_states(N, t1, t2):
    E, psi = eigenvalue_solver(Hamiltonian(N, t1, t2, "obc"))
    pair = psi[:, np.argsort(np.abs(E))[:2]]          # the two states closest to E = 0
    M = pair[0::2, :].conj().T @ pair[0::2, :]        # 2x2 matrix of weights on the A sites
    weights, c = np.linalg.eigh(M)
    left = pair @ c[:, 1]                             # combination with the most weight on A
    right = pair @ c[:, 0]                            # the other one: most weight on B
    return left, right


def edge_states_per_end(N, t1, t2):
    E = Numerical_energy_spectrum(N, t1, t2, "obc")
    count = 0
    for i in range(len(E)):
        if np.abs(E[i]) < 0.5*np.abs(t1 - t2):
            count += 1
    return count / 2

def bulk_boundary_correspondence(N, t1, t2):
    nu = round(winding_number(t1, t2))
    n_edge = edge_states_per_end(N, t1, t2)
    return nu, n_edge, nu == n_edge


# ---------- Dimer limits, OBC and PBC ----------
t = 1.0
E1 = Numerical_energy_spectrum(N, t, 0.0, "obc")
E2 = Numerical_energy_spectrum(N, 0.0, t, "obc")
E3 = Numerical_energy_spectrum(N, 0.0, t, "pbc")
obc_intra = np.allclose(np.abs(E1), t)
obc_inter = np.sum(np.isclose(E2, 0)) == 2 and np.sum(np.isclose(np.abs(E2), t)) == 2*N - 2
pbc_inter = np.allclose(np.abs(E3), t)
show(f"Dimer limits at N = {N}, t = {t:g}",
        ("case", "boundary", "pass"),
        (("t1 = t, t2 = 0, all |E| = t", "obc", yn(obc_intra)),
        ("t1 = 0, t2 = t, two zero modes", "obc", yn(obc_inter)),
        ("t1 = 0, t2 = t, all |E| = t", "pbc", yn(pbc_inter)),
        ("dimer_limits_test()", "obc and pbc", yn(dimer_limits_test(N, t)))))

    # ---------- Bulk-boundary correspondence on both sides of t1/t2 = 1 ----------

def test_bulk_boundary_correspondence():
    bbc = []
    for a in (0.2, 0.4, 0.6, 0.8, 1.2, 1.4, 1.6, 1.8):
        nu, n_edge, agree = bulk_boundary_correspondence(100, a, 1.0)
        bbc.append((f"{a:g}", "1", nu, f"{n_edge:g}", yn(agree)))
    show("Bulk-boundary correspondence, N = 100, t2 = 1 (away from 0.95–1.05)",
         ("t1", "t2", "winding", "edge states per end", "agree"), bbc)


def weight_of_edge_state_on_wrong_sublattice(N, t1, t2):
    weights = []
    points = [(N, t1, t2)] if 0 < t1 < t2 else []
    if not points or abs(t1 / t2 - 0.4) > 1e-9:
        points.append((N, 0.4 * t2, t2))
    for n, a, b in points:
        left, right = edge_states(n, a, b)
        on_B = np.sum(np.abs(left[1::2])**2)     # left edge state lives on A
        on_A = np.sum(np.abs(right[0::2])**2)    # right edge state lives on B
        weights.append((n, f"{a:g}", f"{b:g}", f"{on_B:.3e}", f"{on_A:.3e}"))
    show("Edge-state weight on the wrong sublattice (expect about 1e-24)",
         ("N", "t1", "t2", "left on B", "right on A"), weights)


def edge_state_splitting(t1, t2):
    if 0 < t1 < t2:
        N_list = np.arange(10, 31)
        theory = 2*(t2**2 - t1**2)/t2 * (t1/t2)**N_list
        N_list, theory = N_list[theory > 1e-13], theory[theory > 1e-13]
        if len(N_list) >= 2:
            splitting = []
            for N_i in N_list:
                E_i = Numerical_energy_spectrum(int(N_i), t1, t2, "obc")
                splitting.append(E_i[int(N_i)] - E_i[int(N_i) - 1])
            slope, _ = np.polyfit(N_list, np.log(splitting), 1)
            show("Edge-state splitting against N",
                 ("fitted slope", "theory ln(t1/t2)"),
                 ((f"{slope:.4f}", f"{np.log(t1/t2):.4f}"),))
        else:
            print("\nEdge-state splitting skipped: below rounding error for N >= 10.", flush=True)
    else:
        print("\nEdge-state splitting skipped: needs 0 < t1 < t2.", flush=True)


def winding_number_check():
    print("\nWinding-number test: " + yn(test_winding_number()), flush=True)

test_bulk_boundary_correspondence()
weight_of_edge_state_on_wrong_sublattice(N, t1, t2)
edge_state_splitting(t1, t2)
winding_number_check()
