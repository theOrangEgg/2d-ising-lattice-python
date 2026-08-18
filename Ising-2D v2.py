import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import scipy.signal  # Import specifically, not just scipy

# ====================================
# Initial conditions and variables 
# ====================================

T = 2           # Reduced temperature (set to between 1 and 3)
GRID_SIZE = 50
J = 1           # Joules
TOLERANCE = 0.05
MAX_STEPS = 1000000 # lock-out condition in case simulation takes too long
KB = 1          # Reduced Boltzmann
RECORD_INTERVAL = 100

# ==================
# Set up lattice
# ==================
lattice = np.random.choice([-1, 1], size=(GRID_SIZE, GRID_SIZE))

# ==================
# Total energy
# ==================
def get_energy(lattice, J):
    kernel = np.array([[0, 1, 0], 
                       [1, 0, 1], 
                       [0, 1, 0]])
    
    interaction_energy = -J * lattice * scipy.signal.convolve2d(
        lattice, kernel, mode='same', boundary='wrap'
    )
    return interaction_energy.sum()

# ==================
# Equilibrium check
# ==================
def is_equilibrium(energy_history, tolerance):
    if len(energy_history) == 0 :  # Need enough data
        return False
    
    window_size = min(200, len(energy_history))
    recent_energies = energy_history[-window_size:]
    
    mean_energy = np.mean(recent_energies)
    if abs(mean_energy) < 1e-10:  # Avoid division by zero
        return False
    
    # Check both fluctuation and trend
    min_energy = np.min(recent_energies)
    max_energy = np.max(recent_energies)
    rel_fluctuation = (max_energy - min_energy) / abs(mean_energy)
    
    # Check for trend using linear fit
    x = np.arange(len(recent_energies))
    slope = np.polyfit(x, recent_energies, 1)[0]
    rel_slope = abs(slope / abs(mean_energy))
    
    return rel_fluctuation < tolerance and rel_slope < tolerance/10

# ======================
# Metropolis function 
# ======================
def metropolis_until_equilibrium(lattice, T, J, tolerance, max_steps):
    grid_size = lattice.shape[0]
    
    # Storage for history (sampled periodically)
    energy_history = [get_energy(lattice, J)]
    lattice_history = [lattice.copy()]
    magnetisation_history = [np.mean(lattice)]
    
    step = 0
    equilibrium = False
    
    while not equilibrium and step < max_steps:
        # Pick random spot
        rand_i = np.random.randint(0, grid_size)
        rand_j = np.random.randint(0, grid_size)
        
        S = lattice[rand_i, rand_j]
        
        # Periodic boundary conditions, changed in V2
        up = lattice[(rand_i-1) % grid_size, rand_j]
        down = lattice[(rand_i+1) % grid_size, rand_j]
        left = lattice[rand_i, (rand_j-1) % grid_size]
        right = lattice[rand_i, (rand_j+1) % grid_size]
        N_sum = up + down + left + right
        
        # Energy change for flip
        d_E = 2 * J * S * N_sum
        
        # Metropolis acceptance
        if d_E <= 0 or np.random.rand() < np.exp(-d_E/T):
            lattice[rand_i, rand_j] = -S
        
        # Record periodically, every [100] steps, as not to overload simulation
        if step % RECORD_INTERVAL == 0:
            current_energy = get_energy(lattice, J)
            energy_history.append(current_energy)
            lattice_history.append(lattice.copy())
            magnetisation_history.append(np.mean(lattice))
            
            # Check for equilibrium
            if len(energy_history) > 100:
                equilibrium = is_equilibrium(energy_history, TOLERANCE)
                
                # Print progress
                if len(energy_history) % 20 == 0:
                    recent_mean = np.mean(energy_history[-100:])
                    print(f"Step {step}: Energy = {current_energy:.4f}, "
                          f"Mean = {recent_mean:.4f}, |m| = {abs(magnetisation_history[-1]):.4f}")
        
        step += 1
    
    return lattice, lattice_history, energy_history, magnetisation_history



# Run simulation
final_lattice, lattice_history, energy_history, magnetisation_history = metropolis_until_equilibrium(lattice, T, J, TOLERANCE, MAX_STEPS)

# ==========
# Animation
# ==========

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
# First time uisng multiple plots on one page, this was helpful

# Lattice animation
image = ax1.imshow(lattice_history[0], vmin=-1, vmax=1)
ax1.set_title(f"2D Ising Lattice")

# Energy plot
ax2.set_xlim(0, len(energy_history))
ax2.set_ylim(min(energy_history) * 1.1, max(energy_history) * 1.1)
ax2.set_xlabel("Step number")
ax2.set_ylabel("Energy / J")
ax2.set_title("Energy vs Time")
ax2.grid(True)
energy_line, = ax2.plot([], [], 'b-')
equilibrium_line = ax2.axhline(y=np.mean(energy_history[-RECORD_INTERVAL:]) if len(energy_history) > RECORD_INTERVAL else 0, 
                               color='r', linestyle='--', label='Current mean')

def animate(frame):
    # Update lattice
    image.set_array(lattice_history[frame])
    ax1.set_title(f"Ising Model (T={T}K)")
    
    # Update energy plot
    energy_line.set_data(range(frame+1), energy_history[:frame+1])
    
    # Update equilibrium line, given sufficient data
    if frame > RECORD_INTERVAL:
        equilibrium_line.set_ydata([np.mean(energy_history[max(0, frame-RECORD_INTERVAL):frame+1])] * 2)
    
    return image, energy_line, equilibrium_line


n_frames = len(lattice_history)
animate_lattice = animation.FuncAnimation(fig, animate, frames=n_frames, 
                                         interval=50, blit=True, repeat=False) 
# repeat = False was a solution to long-term bug I had where the animation would run for about 5 seconds and reset 


plt.tight_layout() # Convenient find to sort a bug of every graph being mashed together
plt.show()


# ==================================
# Plotting results on second window
# ==================================

fig, axes = plt.subplots(2, 2, figsize=(8, 8))

# Energy evolution
axes[0, 0].plot(energy_history, 'b-')
axes[0, 0].axhline(y=np.mean(energy_history[-200:]), color='r', linestyle='--')
axes[0, 0].set_xlabel('Step number')
axes[0, 0].set_ylabel('Energy / Joules')
axes[0, 0].set_title('Energy Evolution')
axes[0, 0].grid(True)


# Magnetisation evolution
axes[0, 1].plot(magnetisation_history, 'g-')
axes[0, 1].set_xlabel('Step number')
axes[0, 1].set_ylabel('Magnetisation')
axes[0, 1].set_title('Magnetisation Evolution')
axes[0, 1].grid(True)


# Final Ising Lattice
axes[1, 0].imshow(final_lattice, vmin=-1, vmax=1)
axes[1, 0].set_title(f'Final Configuration (T={T}K)')


# Energy histogram (equilibrium distribution)
axes[1, 1].hist(energy_history[-200:], bins=30, color='blue', edgecolor='black')
axes[1, 1].axvline(x=np.mean(energy_history[-200:]), color='red', linestyle='--')
axes[1, 1].set_xlabel('Energy / Joules')
axes[1, 1].set_ylabel('Probability')
axes[1, 1].set_title('Energy Distribution (Equilibrium)')
axes[1, 1].grid(True)

plt.tight_layout()
plt.show()