import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MultipleLocator
from scipy.spatial.transform import Rotation
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Polygon as PlotPolygon
from shapely.geometry import Polygon
import time

def draw_grid(grid_size, fig_width, title_name='Tetris Game', set_grid=True):
    fig, ax = plt.subplots(figsize=(fig_width, fig_width*grid_size[1]/grid_size[0]))
    ax.set_title(title_name)
    # ax.set_xlabel('X')
    # ax.set_ylabel('Y')
    ax.set_xlim(0, grid_size[0])
    ax.set_ylim(0, grid_size[1])
    ax.tick_params(axis='both', which='both', bottom=False, left=False, labelbottom=False, labelleft=False) # disable tick num and label

    ax.xaxis.set_major_locator(MultipleLocator(1)) # make grid unit 1
    ax.yaxis.set_major_locator(MultipleLocator(1))
    if set_grid: ax.grid(True, linestyle='--', which='major', alpha=0.6)
    ax.set_aspect('equal', adjustable='box') # important to prevent distortion of shapes

    return fig, ax

def draw_shape(ax, XY, border_color, fill_color, name):
    ax.plot(XY[0], XY[1], color=border_color, linestyle='-', linewidth=2, label=name)
    ax.fill(XY[0], XY[1], color=fill_color, alpha=0.5)

def transform_object(points, angle_deg, translation):
    # translation: list with size 2
    center = points[:, 0].reshape(2, 1) # assumes first point to be the center
    points_centered = points - center
    r = Rotation.from_euler('z', angle_deg, degrees=True)
    points_3D = np.vstack((points_centered, np.zeros_like(points_centered[0, :]))).T # (N, 3)
    
    rotated_points_3D = r.apply(points_3D) # (N, 3)
    rotated_points_final = rotated_points_3D[:, :2].T + center
    final_points = rotated_points_final + np.array(translation).reshape(2, 1)
    
    return final_points # [2, N]

def add_animation_element(ax, obj_XY_init, facecolor, edgecolor, label):
    """Initializes the Polygon patche for each object."""
    
    obj_XY_transformed = transform_object(obj_XY_init, 0, [0, 0])
    obj_patch = PlotPolygon(obj_XY_transformed.T, closed=True, facecolor=facecolor, alpha=0.5, edgecolor=edgecolor, linewidth=2, label=label)
    ax.add_patch(obj_patch)
    
    ax.legend()
    return obj_patch

def animate_optimized(frame, obj_patch, obj_XY_init, MAX_FALL_DISTANCE, FALL_STEP_SIZE, FALL_ANGLE):
    """
    Updates the position of the L-shape patch.
    This function ONLY calculates new coordinates and updates the existing L_patch.
    """
    
    # Clamp the fall distance to prevent the object from going below Y=0
    actual_fall_distance = min(frame * FALL_STEP_SIZE, MAX_FALL_DISTANCE)

    # Transform object coordinates
    obj_XY_new = transform_object(obj_XY_init, 
                                angle_deg = FALL_ANGLE, 
                                translation = [0, -actual_fall_distance])
                                
    # Update the existing plot object -- efficient 
    obj_patch.set_xy(obj_XY_new.T) # (N, 2)

    print('frame', frame)
    # Return the updated artists for blitting
    return (obj_patch,)

def animate_all(frame, patches, obj_dict, frame_list):
    for id in range(len(frame_list)):
        # print("frame ", frame, " id ", id, " prev frame ",  sum(frame_list[:id]), " curr frame ", sum(frame_list[:id+1]))
        if frame >= sum(frame_list[:id]) and frame < sum(frame_list[:id+1]):
            # print("current obj id", id)
            current_obj = obj_dict[id]
            current_id = id

    actual_fall_distance = min((frame - sum(frame_list[:current_id])+1) * FALL_STEP_SIZE, current_obj['fall_distance'])
    obj_XY_new = transform_object(current_obj['start_pos'], 
                                  angle_deg = 0, # visualization!!
                                  translation = [0, -actual_fall_distance])
                                
    # Update the existing plot object -- efficient 
    patches[current_id].set_xy(obj_XY_new.T) # (N, 2)
    patches[current_id].set_visible(True)

    # print('frame', frame)

    return patches

def animate_start_goal(frame, patches, obj_seq_dict, frame_list):
    current_id = int(frame / 2)
    current_obj = obj_seq_dict[current_id]
    if frame % 2 == 0:
        current_pos = current_obj['start_pos']
    else:
        current_pos = current_obj['goal_pos'] 
        # plt.savefig("video/tangram_" + str(current_id)+".png")

    # Update the existing plot object -- efficient 
    patches[current_id].set_xy(current_pos.T) # (N, 2)
    patches[current_id].set_visible(True)
    # print('frame', frame)

    return patches

def get_min_max(obj_shape):
    min_x = obj_shape[0, :].min()
    max_x = obj_shape[0, :].max()
    min_y = obj_shape[1, :].min()
    max_y = obj_shape[1, :].max()   
    return min_x, max_x, min_y, max_y

def calculate_start_pos(obj_shape, grid_size):
    # obj_shape [2, N+1], row 1 is x position of each node, row 2 is y position of each node
    min_x, max_x, _, max_y = get_min_max(obj_shape)

    offset_y = grid_size[1] - max_y
    offset_x = np.random.randint(-min_x, grid_size[0]-max_x+1) # sample integets [low, high) high not included

    start_pos = obj_shape.copy()
    start_pos[0, :] += offset_x
    start_pos[1, :] += offset_y
    return start_pos

def calculate_goal_pos(obj_start_pos, voxel_map, resolution=1):
    # orientation not changed, just falls
    fall_distance = obj_start_pos[1, :].min()

    goal_pos = obj_start_pos.copy()
    goal_pos[1, :] -= fall_distance
    rows, cols = get_occupied_voxels(goal_pos)
    for _ in range(int(fall_distance/resolution)):
        # if not occupied 
        if not voxel_map[rows, cols].any():
            return fall_distance, goal_pos, rows, cols
        else:
            fall_distance -= resolution
            goal_pos[1, :] += resolution
            cols += 1
    
    print("object not falling")
    return 0, obj_start_pos, rows, cols

def get_min_height(obj_pos):
    # [2, N+1]
    return np.sum(obj_pos[1, :-1])

# greedy algorithm
def optimize_height(obj_shape, voxel_map, gird_size, resolution=1):
    # for a fixed orientation, calculate the best
    min_x, max_x, min_y, max_y = get_min_max(obj_shape)
    obj_start_pos = np.vstack([obj_shape[0, :], 
                               obj_shape[1, :] + gird_size[1]-max_y]) # lift it to top
    min_height_value = (obj_shape.shape[1] -1) * grid_size[1] # []get_min_height(obj_start_pos)
    offset_y = -obj_start_pos[1, :].min()
    for _ in range(int(-offset_y/resolution)+1): # plus 1 really matters
        for offset_x in range(-min_x, gird_size[0]-max_x+1, 1):
            current_pos = np.vstack([obj_start_pos[0, :] + offset_x, 
                                     obj_start_pos[1, :] + offset_y])
            rows, cols = get_occupied_voxels(current_pos)
            # if not occupied
            if not voxel_map[rows, cols].any():
                current_height = get_min_height(current_pos)
                if current_height <= min_height_value:
                    min_height_value = current_height
                    best_goal_pos = current_pos
                    best_rows, best_cols = rows, cols
                    obj_start_pos[0, :] += offset_x # align in x with goal
                    return True, obj_start_pos, best_goal_pos, best_rows, best_cols
        offset_y += resolution

    print("----Fail to find a solution---")
    return False, obj_start_pos, obj_start_pos, 0, 0

def optimize_oriented_height(obj_shape, voxel_map, gird_size, resolution=1):
    solution_found = False
    angles = [0, 90, 180, 270]
    min_height_value = (obj_shape.shape[1] -1) * grid_size[1]
    best_goal_pos, best_rows, best_cols, best_angle = 0, 0, 0, 0
    for angle in angles:
        obj_oriented = np.round(transform_object(obj_shape, angle, [0, 0])).astype(int)
        # print(obj_oriented)
        found, _, goal_pos, rows, cols = optimize_height(obj_oriented, voxel_map, gird_size, resolution)
        current_height = get_min_height(goal_pos)
        if found and current_height < min_height_value:  # can have multiple same solutions!!!
            solution_found = True
            min_height_value = current_height
            best_goal_pos, best_rows, best_cols, best_angle = goal_pos, rows, cols, angle
    print(f"solution found: {solution_found}, optimized angle: {best_angle}, min height: {min_height_value}")
    return solution_found, best_goal_pos, best_rows, best_cols

def check_collision(A_pos, B_pos):
    # Convert your numpy arrays to Shapely Polygons
    poly_A = Polygon(A_pos.T)
    poly_B = Polygon(B_pos.T)

    if poly_A.intersects(poly_B):
        print("Collision Detected!") # when the nodes conincide, they are detected to collide!!
    else:
        print("No Collision!")

# is heightmap good enough?
def obj2heightmap(obj_pos):
    # assume obj positions are integer?

    # convex decomposition? 
    pass

#  Assumes the obj shape is made up by small voxels
def get_occupied_voxels(poly_coords, resolution=1):
    # poly_coords is (2, N)
    x_coords = poly_coords[0]
    y_coords = poly_coords[1]
    x_min, x_max = np.min(x_coords), np.max(x_coords)
    y_min, y_max = np.min(y_coords), np.max(y_coords)

    obj_polygon = Polygon(poly_coords.T)
    occupied_list = []
    for voxel_id_x in range(int(x_min/resolution), int(x_max/resolution)):
        # print(voxel_id_x)
        for voxel_id_y in range(int(y_min/resolution), int(y_max/resolution)):
            voxel_polygon = Polygon([(voxel_id_x*resolution, voxel_id_y*resolution), 
                                     (voxel_id_x*resolution + resolution, voxel_id_y*resolution), 
                                     (voxel_id_x*resolution + resolution, voxel_id_y*resolution + resolution), 
                                     (voxel_id_x*resolution, voxel_id_y*resolution + resolution)])
            if voxel_polygon.within(obj_polygon):
                # print(f"voxel id({voxel_id_x, voxel_id_y})")
                occupied_list.append((voxel_id_x, voxel_id_y))
    
    # print(f"occupied: {occupied_list}")
    occupied_array = np.array(occupied_list)
    rows_arr, cols_arr = occupied_array[:, 0], occupied_array[:, 1]

    # rows, cols = zip(*occupied_list)
    # rows_arr, cols_arr = np.array(rows), np.array(cols)
    return rows_arr, cols_arr

# voxels in [rows, cols] are occupied by a new object
def update_voxels(voxel_map, rows, cols):
    voxel_map[rows, cols] = True
    return voxel_map

def get_polygon_heightmap(poly_coords, resolution=1):
    # poly_coords is (2, N)
    x_coords = poly_coords[0]
    y_coords = poly_coords[1]
    x_min, x_max = np.min(x_coords), np.max(x_coords)
    x_samples = np.arange(x_min, x_max + resolution, resolution)
    
    top_profile = []
    bottom_profile = []

    # For each sample X, find the vertical range
    for x in x_samples:
        y_intersections = []
        
        # Check every edge of the polygon
        for i in range(len(x_coords) - 1):
            x1, x2 = x_coords[i], x_coords[i+1]
            y1, y2 = y_coords[i], y_coords[i+1]
            
            # If x is within the bounds of this segment
            if min(x1, x2) <= x <= max(x1, x2):
                if x1 == x2: # Vertical line
                    # print(f"prev  {y_intersections}")
                    y_intersections.extend([y1, y2])
                    # print(f"after {y_intersections}")
                else:
                    # Linear interpolation (y = mx + b)
                    y_val = y1 + (y2 - y1) * (x - x1) / (x2 - x1)
                    y_intersections.append(y_val)

        if y_intersections:
            top_profile.append(max(y_intersections))
            bottom_profile.append(min(y_intersections))
        else:
            top_profile.append(np.nan)
            bottom_profile.append(np.nan)

    heightmap = np.array(top_profile) - np.array(bottom_profile)
    return x_samples, heightmap, np.array(top_profile), np.array(bottom_profile)

def update_heightmap(heightmap, obj_pos, resolution=1):
    x_samples, _, obj_heightmap_top, _ = get_polygon_heightmap(obj_pos, resolution)
    # print(f"obj-pos: {obj_pos}")
    print(f"X-samples: {x_samples}")
    # print(f"heightmap: {heightmap}")
    print(f"obj heights: {obj_heightmap_top}")

    for i in range(len(x_samples)):
        heightmap_id = int(x_samples[i])
        heightmap[heightmap_id] = max(heightmap[heightmap_id], obj_heightmap_top[i])
    print(f"updated heightmap: {heightmap}")
    return heightmap
