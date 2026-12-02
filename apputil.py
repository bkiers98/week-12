import numpy as np
from IPython.display import clear_output
import time
from scipy.signal import convolve2d
import seaborn as sns
import matplotlib.pyplot as plt


def update_board(current_board):
    """
    Takes in a binary NumPy array and performs one step of
    Conway's Game of Life on the array.
    """
    kernel = np.array([
        [1, 1, 1],
        [1, 0, 1],
        [1, 1, 1]
    ])
    if np.all((current_board == 0) | (current_board == 1)):
        num_neighbors = convolve2d(current_board, kernel,
                                mode='same', boundary='fill')
    else:
        raise ValueError('input must be a binary NumPy Array')

    updated_board = np.where(
        num_neighbors == 2,
        current_board,
        np.where(num_neighbors == 3, 1, 0)
    )

    return updated_board


def show_game(game_board, n_steps=10, pause=0.5):
    """
    Show `n_steps` of Conway's Game of Life, given the `update_board` function.

    Parameters
    ----------
    game_board : numpy.ndarray
        A binary array representing the initial starting conditions for Conway's Game of Life. In this array, ` represents a "living" cell and 0 represents a "dead" cell.
    n_steps : int, optional
        Number of game steps to run through, by default 10
    pause : float, optional
        Number of seconds to wait between steps, by default 0.5
    """
    for step in range(n_steps):
        clear_output(wait=True)

        # update board
        game_board = update_board(game_board)

        # show board
        sns.heatmap(game_board, cmap='tab20c_r', 
                    cbar=False, square=True, linewidths=1)
        plt.title(f'Board State at Step {step + 1}')
        plt.show()

        # wait for the next step
        if step + 1 < n_steps:
            time.sleep(pause)
