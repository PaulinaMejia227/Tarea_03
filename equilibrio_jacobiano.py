import numpy as np

# -----------------------------
# Parámetros del problema
# -----------------------------
g = 9.81
k = 0.002
v_eps = 1e-6  # para proteger división por cero en gamma_dot

# -----------------------------
# Dinámica no lineal: x = [v, gamma], entrada u
# -----------------------------
def f(x, u):
    v, gamma = x
    v_safe = np.sign(v) * max(abs(v), v_eps)  # evita v=0 en 1/v

    v_dot = u - g * np.sin(gamma) - k * v * abs(v)
    gamma_dot = -(g / v_safe) * np.cos(gamma)

    return np.array([v_dot, gamma_dot], dtype=float)

# -----------------------------
# Jacobiano numérico por diferencias finitas
# A = df/dx en el punto (x*, u*)
# -----------------------------
def jacobian_numeric(x_star, u_star, h=1e-6):
    n = len(x_star)
    A = np.zeros((n, n), dtype=float)
    f0 = f(x_star, u_star)

    for i in range(n):
        dx = np.zeros(n)
        dx[i] = h
        fp = f(x_star + dx, u_star)
        fm = f(x_star - dx, u_star)
        A[:, i] = (fp - fm) / (2*h)

    return A

# -----------------------------
# Jacobiano analítico (asumiendo v*>0 para derivar v|v| = v^2)
# Si v*<0, cambia el signo en d/dv(v|v|) = 2|v| (en general)
# -----------------------------
def jacobian_analytic(x_star):
    v, gamma = x_star

    # Derivada general: d/dv (v|v|) = 2|v|
    dv_term = 2.0 * abs(v)

    a11 = -k * dv_term
    a12 = -g * np.cos(gamma)

    # gamma_dot = -(g/v)*cos(gamma)
    v_safe = np.sign(v) * max(abs(v), v_eps)
    a21 = (g * np.cos(gamma)) / (v_safe**2)  # d/dv
    a22 = (g / v_safe) * np.sin(gamma)       # d/dgamma

    return np.array([[a11, a12],
                     [a21, a22]], dtype=float)

# -----------------------------
# Elegimos un equilibrio "simple"
# gamma* = -pi/2 => cos=0 -> gamma_dot=0
# Escoges v*>0 y calculas u* para que v_dot=0
# -----------------------------
def compute_u_star(v_star, gamma_star):
    return g*np.sin(gamma_star) + k*v_star*abs(v_star)

def classify_stability(eigs):
    re = np.real(eigs)
    if np.all(re < 0):
        return "ESTABLE (atractor local)"
    if np.all(re > 0):
        return "INESTABLE (repulsor local)"
    if np.any(re > 0) and np.any(re < 0):
        return "INESTABLE tipo silla (saddle)"
    return "MARGINAL / revisar (algún Re=0)"

def main():
    v_star = 80.0
    gamma_star = -np.pi/2
    u_star = compute_u_star(v_star, gamma_star)
    x_star = np.array([v_star, gamma_star], dtype=float)

    print("=== Punto nominal (equilibrio) ===")
    print(f"v*     = {v_star:.6f}  m/s")
    print(f"gamma* = {gamma_star:.6f} rad  ({gamma_star*180/np.pi:.3f} deg)")
    print(f"u*     = {u_star:.6f}\n")

    print("Chequeo f(x*,u*) (debe ser ~ [0,0]):")
    print(f(x_star, u_star), "\n")

    A_num = jacobian_numeric(x_star, u_star)
    A_ana = jacobian_analytic(x_star)

    print("=== Jacobiano A (numérico) ===")
    print(A_num, "\n")

    print("=== Jacobiano A (analítico) ===")
    print(A_ana, "\n")

    print("Diferencia (num - analítico):")
    print(A_num - A_ana, "\n")

    eigs = np.linalg.eigvals(A_num)
    print("=== Autovalores de A ===")
    for lam in eigs:
        print(lam)

    print("\nConclusión:", classify_stability(eigs))

    # Interpretación rápido/lento: modo más rápido = |Re(lambda)| grande
    re = np.real(eigs)
    re_nonzero = [abs(r) for r in re if abs(r) > 1e-12]
    if re_nonzero:
        fastest = max(re_nonzero)
        slowest = min(re_nonzero)
        print(f"\nModo más rápido ~ |Re(λ)|={fastest:.6f}  => tau ~ 1/|Re(λ)|={1/fastest:.3f} s")
        print(f"Modo más lento  ~ |Re(λ)|={slowest:.6f}  => tau ~ 1/|Re(λ)|={1/slowest:.3f} s")

if __name__ == "__main__":
    main()