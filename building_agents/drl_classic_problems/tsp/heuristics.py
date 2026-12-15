import numpy as np
import random
import math

def nearest_neighbor_tsp(start_city_idx, dist_matrix):
    """
    Computes a TSP tour starting from a specified city using the greedy Nearest Neighbor heuristic.
    
    Parameters:
      start_city_idx (int): Index of the starting city.
      dist_matrix (ndarray): Precomputed 2D distance matrix.
      
    Returns:
      path (list): List of city indices completing the closed tour.
      cost (float): Total tour distance.
    """
    num_cities = len(dist_matrix)
    path = [start_city_idx]
    unvisited = set(range(num_cities))
    unvisited.remove(start_city_idx)
    current = start_city_idx
    cost = 0.0

    while unvisited:
        # Greedy action: choose the nearest unvisited node
        next_city = min(unvisited, key=lambda x: dist_matrix[current, x])
        cost += dist_matrix[current, next_city]
        path.append(next_city)
        unvisited.remove(next_city)
        current = next_city

    # Return back to starting city to complete the loop
    cost += dist_matrix[current, start_city_idx]
    path.append(start_city_idx)
    return path, cost

def calculate_path_cost(path, dist_matrix):
    """
    Helper function to sum the total cost of a sequential path.
    """
    return sum(dist_matrix[path[i], path[i+1]] for i in range(len(path)-1))

def two_opt_tsp(initial_path, dist_matrix):
    """
    Optimizes an initial complete tour using the 2-opt local search heuristic by iteratively 
    swapping edge pairs to remove overlapping paths.
    
    Parameters:
      initial_path (list): Complete tour including start/end nodes.
      dist_matrix (ndarray): Precomputed distance matrix.
      
    Returns:
      best_path (list): Optimized complete tour.
      best_cost (float): Optimized tour cost.
    """
    best_path = list(initial_path)
    best_cost = calculate_path_cost(best_path, dist_matrix)
    improved = True
    while improved:
        improved = False
        # Systematically test all 2-edge combinations
        for i in range(1, len(best_path) - 2):
            for k in range(i + 1, len(best_path) - 1):
                # Reverses route segment between index i and k
                new_path = best_path[0:i] + best_path[i:k+1][::-1] + best_path[k+1:]
                new_cost = calculate_path_cost(new_path, dist_matrix)
                if new_cost < best_cost:
                    best_path = new_path
                    best_cost = new_cost
                    improved = True
                    break
            if improved:
                break
    return best_path, best_cost
