from types import SimpleNamespace

root = 'c:\\Users\\IMAE\\Desktop\\Doctorado\\Paper_2\\' # REPLACE WITH YOUR OWN PATH

hcp_config = SimpleNamespace(
    # -------------- PATHS
    DATA_PATH = root + 'data/hcp/',
    OPT_PATH = root + 'results/optimization_hcp/',
    PROP_PATH = root + 'results/properties_hcp/',   
    # -------------- FROM THE DATA ITSELF
    # Every group on the cohort
    GROUP_NAMES = ['Emotion', 'Gambling', 'Language', 'Memory', 'Motor', 'Relational', 'Rest', 'Social'],
    # Number of nodes in the parcellation
    N_NODES = 80,
    # Repetition time of the scans
    TR = 0.72,
    # -------------- FOR SIMULATIONS
    # Lenght of transient part
    N_TRANSIENT = 80,
    # Integration time step
    DT = 0.09,
    # Noise scale
    SIGMAS = (0.01, 0.01),
    # Bandpass filter parameters
    K = 2,
    F_RANGE = (0.008, 0.08),
)

adni_config = SimpleNamespace(
    # -------------- PATHS
    DATA_PATH = root + 'data/adni/',
    OPT_PATH = root + 'results/optimization_adni/',
    PROP_PATH = root + 'results/properties_adni/',  
    # -------------- FROM THE DATA ITSELF
    # Every group on the cohort
    GROUP_NAMES = ['AD', 'HC', 'MCI'],
    # Number of nodes in the parcellation
    N_NODES = 80,
    # Repetition time of the scans
    TR = 3,
    # -------------- FOR SIMULATIONS
    # Lenght of transient part
    N_TRANSIENT = 80,
    # Integration time step
    DT = 0.1,
    # Noise scale
    SIGMAS = (0.01, 0.01),
    # Bandpass filter parameters
    K = 2,
    F_RANGE = (0.008, 0.08),
)

grid_search_params = SimpleNamespace(
    G_MIN = 0, 
    G_MAX = 2.8,
    G_STEP = 0.1,
    A_MIN = -0.2, 
    A_MAX = 0.02,
    A_STEP = 0.005,
)

adam_params = SimpleNamespace(
    N_STEPS = 100,
    BATCH_SIZE = 12,
    MAX_LR_STEP_3 = 5e-2,
    MAX_LR_STEP_4 = 1e-2,
)

SEED = 18
N_SIMULATIONS = 20