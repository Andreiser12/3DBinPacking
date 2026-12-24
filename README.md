# 3D Bin Packing Optimizer

A desktop app that packs a set of boxes into a 3D container so that as much of its volume as possible is filled. It compares two metaheuristics on the same data, a Genetic Algorithm and Tabu Search, and shows every placement step in 3D.

## Preview

![3D Bin Packing preview](media/bin_packing_preview.gif)

## How It Works

Both methods rely on the same placement rule, the **Extreme Points heuristic**. The container keeps a list of extreme points, the corners where a box may go next, starting with the origin. Each box is tried at these points from the lowest up, and at each point in every orientation it allows. It is placed at the first point and orientation where it stays inside the container, overlaps nothing and rests on something, either the floor or the box below its center. The point it used is removed, and new ones are added at the right, front and top corners of the box.

![Extreme points after six boxes](media/images/extreme_points.png)

*The packing after the first six boxes. The cyan dots are the extreme points the next box can be placed at. The slider below replays the solution one box at a time, so you can see where every point came from.*

So for a given set of boxes, the packing depends on the order in which they are placed and on which extreme point each one takes. The two methods search that space in different ways. The fitness of a solution is the volume it manages to place.

**Genetic Algorithm.** Built with DEAP, each individual holds two arrays: a permutation of the boxes and an orientation from 0 to 5 for each of them. Parents are picked by tournament selection with three contestants. The order is crossed with Partially Matched Crossover, so no box is lost or repeated, and the orientations with Two-Point Crossover. Mutation swaps two boxes in the order and gives random boxes a new orientation. An elitism ratio sets how many of the best individuals found so far (kept in a Hall of Fame) are copied unchanged into the next generation.

**Tabu Search.** It sorts the boxes from largest to smallest volume and searches over a different choice: for each box, which extreme point to use, the first, the second and so on. A neighbor changes that choice by one for a single box. Each step moves to the best neighbor in a sampled neighborhood, even if it is worse than the current one, which lets the search climb out of local optima. Recent moves go into a fixed-size tabu list and are forbidden for a while, unless one of them would beat the best packing found so far (the aspiration criterion). The search stops after too many iterations without improvement.

![Convergence of the two methods on the same data](media/images/comparison.png)

*Both methods on the same 40 boxes in a 10×10×10 container. The x axis counts fitness evaluations rather than iterations, so the two are compared on the work they did. Here Tabu Search reaches its best packing within about 100 evaluations, while the Genetic Algorithm keeps going and ends higher: 91.6% of the volume against 89.2%.*

## Key Features

* Four kinds of test data: unit cubes, equal cubes, a container cut into random pieces that fit exactly, and realistic mixed boxes;
* Genetic Algorithm and Tabu Search, each with its own settings (population, generations, crossover, mutation and elitism; iterations, stagnation limit and tabu list size);
* 3D view of the result that can be rotated with the mouse;
* A slider that replays the packing box by box, with the extreme points shown;
* A comparison window with the convergence of both methods and their fill, placed boxes, evaluations and run time;
* Test data saved to `last_test_data.json`, so both methods run on exactly the same boxes.

## Tech Stack

* Language: Python
* Interface: CustomTkinter
* 3D view and charts: Matplotlib
* Genetic Algorithm: DEAP
* Numerics: NumPy

## How To Run The Application

### Prerequisites

- Python 3.12 or newer

### Installation

1. Clone the repository
```bash
git clone https://github.com/Andreiser12/3DBinPacking.git
cd 3DBinPacking
```
2. Create and activate a virtual environment
```bash
python -m venv .venv
.venv\Scripts\activate
```
3. Install the dependencies
```bash
pip install -r requirements.txt
```

### Running the app

```bash
python 3DBinPacking/app.py
```

Pick a test type and the number of boxes, click **Generate Test Data**, choose a method and press **START**. After running both methods on the same data, **Show Comparison** opens the side-by-side view.

## Project Background

This application was developed by [Spătaru Răzvan-Gabriel](https://github.com/RazvanSpataru05) and [Șerbănescu Andrei](https://github.com/Andreiser12) as the project for **Automata, Computability and Complexity (ACC)**, a 2nd year, 2nd semester course at **Transilvania University of Brașov (UNITBV)**.

The project is licensed under the [MIT License](LICENSE).
