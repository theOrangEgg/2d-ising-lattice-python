import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import scipy

"""
Seemed like a fun little project ot jump into quite a few things for the first time.
I also found it cool that this has some applications in neuroscience, and neural nets 
as we can predict the overall state of the network.

I based my project a lot around this: https://phas.ubc.ca/~rozali/8.pdf and sadly:
https://en.wikipedia.org/wiki/Ising_model 


Further improvements:
Edit the metropolis function run until an equilibrium state is reached.

Calculate equilibrium temperature
""" 


"""
Next Ising model steps might be i) validate/debug the simulation, ii) use the code to measure thermodynamic quantities and locate 
the phase transition.

Model :
Spins live on an L x L lattice and take values s(i,j) in {+1, -1}. The standard nearest-neighbour Hamiltonian is:
H = -J * sum_{} s_a s_b - h * sum_a s_a (usually play with h = 0, J = 1, kB = 1). 

Metropolis update. Pick a site a, propose s_a -> -s_a. Compute dE from the neighbours of a (and the field h, if included). 
Accept with probability min(1, exp(-beta*dE)), where beta = 1/T. [A unit of simulation time is a sweep, L^2 attempted flips.]

Validation: i) implement periodic boundary conditions, ii) Make the energy function consistent with the neighbours used in dE 
(nearest-neighbour only), iii) test: pick a random site, compute dE, flip it, and check H_new - H_old equals dE, iv) 
run limiting cases: T->infinity gives ~random spins (m~0); T->0 gives ordered spins (|m|~1), v) (maybe) track acceptance rate vs T.
Observables:
Energy density e = <H> / N
Magnetisation m = <(1/N) * sum_a s_a> (often plot <|m|> for h=0)
Specific heat cV = (<H^2> - <H>^2) / (N T^2)
Susceptibility chi = (N/T) * (<m^2> - <m>^2)

(Mostly) Physics: i) define time in sweeps and decide on burn-in period to ignore vs measurement sampling periods, 
ii) for a fixed lattice size (L = 32? 64?), scan T from ~1.5 -> ~3.5 and plot mean(|m|), e(T), cV(T), chi(T). 
Locate the critical temperature from the peak in chi or cV (roughly). Repeat for at least a couple more lattice sizes 
to check for finite-size issues.  

"""

# ====================================
# Initial conditions and variables 
# ====================================

T = 2.0 # temp of bath in K
K_reduced = 1 # REDUCED Boltzmann constant
grid_size = 50
Thermo_beta = 1/T
N_steps = 10000
J = 1


# ==================
# Set up lattice
# ==================

random_lattice = np.random.rand(grid_size, grid_size)
lattice = np.zeros((grid_size, grid_size))

threshold_p = 0.5
lattice[random_lattice>=threshold_p] = 1
lattice[random_lattice<(1-threshold_p)] = -1



# ==================
# Total energy
# ==================


# Found a way to do this with a kernel convolution: https://en.wikipedia.org/wiki/Convolution#Fast_convolution_algorithms

def get_energy(lattice, J):
    kernel = np.array([[0, 1, 0], 
                       [1, 0, 1], 
                       [0, 1, 0]])
    
    # Calculate interaction energy
    interaction_energy = -J * lattice * scipy.signal.convolve2d(lattice, kernel, mode='same', boundary='wrap')
    

    return interaction_energy.sum()


# V2: checks if equilibrium state is reached
def is_equilibrium(energy_history, tolerance, check_scope):

    # Get the most recent energy measurements
    recent_energies = energy_history[-check_scope]
    
    # Calculate statistics
    mean_energy = np.mean(recent_energies)
    min_energy = np.min(recent_energies)
    max_energy = np.max(recent_energies)

    rel_fluctuation = (max_energy - min_energy) / abs(mean_energy)
    return rel_fluctuation < tolerance
    

# ======================
# Metropolis function 
# ======================

def metropolis(lattice, T, J, N_steps):

    grid_shape = lattice.shape[0]
    magnetisation = [np.mean(lattice)] 

    tolerance = 0.05
    equilibrium = False
    step = 0

    # Storing energies and lattices for animation

    old_energies = []
    old_energies.append(get_energy(lattice, J))
    old_lattices = []
    old_lattices.append(lattice.copy()) # needed as an array later
    old_magnetisation = []
    old_magnetisation.append(np.mean(lattice))

    # flipped_energy = min(1, np.exp(-d_E * Thermo_beta))

    while equilibrium == False:
        rand_i = np.random.randint(0, grid_shape)
        rand_j = np.random.randint(0, grid_shape)

        S = lattice[rand_i, rand_j]


        # V2: added a modulo so that it uses periodic boundary conditions
        up = lattice[(rand_i-1) % grid_size, rand_j] 
        down = lattice[(rand_i+1) % grid_size, rand_j]
        left = lattice[rand_i, (rand_j-1) % grid_size]
        right = lattice[rand_i, (rand_j+1) % grid_size]
        N_sum = up + down + left + right

        d_E = 2 * J * S * N_sum

        if d_E <= 0 or np.random.rand() < np.exp(-d_E/T):
            lattice[rand_i, rand_j] = -S


        if step % 100 == 0: 
            current_energy = get_energy(lattice, J)
            old_energies.append(current_energy)
            old_lattices.append(lattice.copy())
            old_magnetisation.append(np.mean(lattice))

        equilibrium = is_equilibrium(old_energies, tolerance, check_scope=100)
        
        step += 1

        if step > 100000:
            break

    return lattice, old_lattices, old_energies, old_magnetisation



final_lattice, lattice_history, energy_history, magnetisation_history = metropolis(lattice, T, J, N_steps)

# ============
# Animation
# ============

fig, ax = plt.subplots()
image = ax.imshow(lattice_history[0])
ax.set_title(f"2D Ising Lattice for T = {T} K") 


def animation_update(frame):
    image.set_array(lattice_history[frame])
    return image

animate_lattice = animation.FuncAnimation(fig, animation_update, frames=len(lattice_history), interval = 20)
plt.show()


# plot_image = ax.imshow(pass)

def animate_plot(frame):
    pass

    # magnetisation
    # 

# animate_graph = animation.FuncAnimation(fig, animate_plot, frames=len(lattice_history), interval = 20)
# plt.show()