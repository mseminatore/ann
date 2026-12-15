/* Glue exported to the page. libann sources stay untouched. */
#include <stdio.h>
#include <math.h>
#include "ann.h"
#include "ann_hypertune.h"

extern void js_trial(int trial, int total, double score, double lr, int batch, int opt, int layers, int width, int act, double ms, int is_best);

/* called by the library after each trial; forwards the result to JavaScript */
static void on_trial(int cur, int total, const HypertuneResult *best, const HypertuneResult *r, void *u)
{
	(void)u;
	js_trial(cur, total, r->score, r->learning_rate, (int)r->batch_size, (int)r->optimizer, r->hidden_layer_count,
	         r->hidden_layer_sizes[0], (int)r->hidden_activations[0], r->training_time_ms, r->trial_id == best->trial_id);
}

__attribute__((export_name("showcase_options")))
void showcase_options(HypertuneOptions *o, unsigned seed)
{
	hypertune_options_init(o);
	o->score_func = hypertune_score_accuracy;
	o->progress_func = on_trial;
	o->seed = seed;
	o->verbosity = 0;
}

/* ---------------------------------------------------------------------------------------------
 * Tuning driver. Builds tensors and a train/validation split from flat arrays, then runs one of
 * the library's four search strategies over a learning-rate x batch-size slice of the search
 * space (all other hyperparameters fixed). Each finished trial is forwarded to JavaScript
 * through the library's progress callback.
 * strategy: 0 grid, 1 random, 2 Bayesian (GP), 3 TPE
 * ------------------------------------------------------------------------------------------- */
static HypertuneResult g_results[160];

__attribute__((export_name("showcase_tune")))
int showcase_tune(int strategy, int trials, const real *X, const real *Y, int n,
                  int width, int layers, int act, int opt,
                  real lr_min, real lr_max, int lr_steps,
                  const int *batches, int nb,
                  int epochs, real eps, unsigned seed, unsigned split_seed)
{
	PTensor tin = tensor_create_from_array(n, 2, X), tout = tensor_create_from_array(n, 2, Y);
	DataSplit split;
	if (!tin || !tout || hypertune_split_data(tin, tout, (real)0.7, 1, split_seed, &split) != ERR_OK)
		return ERR_FAIL;

	HyperparamSpace sp;
	hypertune_space_init(&sp);
	sp.learning_rate_min = lr_min;  sp.learning_rate_max = lr_max;
	sp.learning_rate_steps = lr_steps;  sp.learning_rate_log_scale = 1;
	for (int i = 0; i < nb && i < HYPERTUNE_MAX_BATCH_SIZES; i++) sp.batch_sizes[i] = (unsigned)batches[i];
	sp.batch_size_count = nb;
	sp.optimizers[0] = (Optimizer_type)opt;               sp.optimizer_count = 1;
	sp.hidden_layer_counts[0] = layers;                   sp.hidden_layer_count_options = 1;
	sp.hidden_layer_sizes[0] = width;                     sp.hidden_layer_size_count = 1;
	sp.topology_patterns[0] = TOPOLOGY_CONSTANT;          sp.topology_pattern_count = 1;
	sp.hidden_activations[0] = (Activation_type)act;      sp.hidden_activation_count = 1;
	sp.epoch_limit = (unsigned)epochs;  sp.convergence_epsilon = eps;  sp.early_stopping_patience = 0;

	HypertuneOptions o;
	showcase_options(&o, seed);
	srand(seed);

	HypertuneResult best;
	int rc = 0;
	if (strategy == 0)
		rc = hypertune_grid_search(&sp, 2, 2, ACTIVATION_SOFTMAX, LOSS_CATEGORICAL_CROSS_ENTROPY, &split, &o, g_results, 160, &best);
	else if (strategy == 1)
		rc = hypertune_random_search(&sp, trials, 2, 2, ACTIVATION_SOFTMAX, LOSS_CATEGORICAL_CROSS_ENTROPY, &split, &o, g_results, 160, &best);
	else if (strategy == 2)
	{
		BayesianOptions b; bayesian_options_init(&b);
		b.n_initial = 10; b.n_iterations = trials - 10;
		rc = hypertune_bayesian_search(&sp, 2, 2, ACTIVATION_SOFTMAX, LOSS_CATEGORICAL_CROSS_ENTROPY, &split, &o, &b, g_results, 160, &best);
	}
	else
	{
		TPEOptions t; tpe_options_init(&t);
		t.n_startup = 10; t.n_iterations = trials - 10;
		rc = hypertune_tpe_search(&sp, 2, 2, ACTIVATION_SOFTMAX, LOSS_CATEGORICAL_CROSS_ENTROPY, &split, &o, &t, g_results, 160, &best);
	}

	hypertune_free_split(&split);
	tensor_free(tin); tensor_free(tout);
	return rc;
}

/* ---------------------------------------------------------------------------------------------
 * Gaussian-process view. Replays what hypertune_bayesian_search does with the first n finished
 * trials: the observations go into the library's GaussianProcess, and from the 11th trial on the
 * library refits the per-dimension length scales and the noise (gp_fit_hyperparams) before each
 * pick, starting from the previous fit. Then gp_predict and gp_expected_improvement are
 * evaluated on a gw x gh grid of the normalised search space, plus one extra query point.
 * obs: n triples (u, v, score), u = normalised log learning rate, v = batch index / (count - 1).
 * The search's other dimensions (layers, width, optimizer, activation) have one choice each in
 * this demo, so they are constant and do not change the kernel.
 * out: mean[gw*gh], std[gw*gh], ei[gw*gh], then
 *      { query mean, query std, query ei, best score, incumbent, length scale u, length scale v, noise }.
 * ------------------------------------------------------------------------------------------- */
static GaussianProcess g_gp;

__attribute__((export_name("showcase_gp")))
int showcase_gp(const real *obs, int n, int gw, int gh, real xi, int n_initial, real qu, real qv, real *out)
{
	gp_init(&g_gp, 2);
	real best = -1;
	for (int i = 0; i < n; i++)
	{
		if (gp_add_observation(&g_gp, obs + i * 3, obs[i * 3 + 2]) != ERR_OK) break;
		if (obs[i * 3 + 2] > best) best = obs[i * 3 + 2];
	}
	int total = g_gp.n_observations;
	for (int t = n_initial; t <= total; t++)         /* the library tunes before picking trial t + 1 */
	{
		g_gp.n_observations = t;
		gp_fit_hyperparams(&g_gp);
	}
	g_gp.n_observations = total;

	/* the incumbent is the best posterior mean at the observed points, not the best raw score */
	real incumbent = -1e30f;
	for (int i = 0; i < total; i++)
	{
		real m, v;
		gp_predict(&g_gp, g_gp.X[i], &m, &v);
		if (m > incumbent) incumbent = m;
	}

	int cells = gw * gh;
	for (int j = 0; j < gh; j++)
		for (int i = 0; i < gw; i++)
		{
			real x[2] = { (real)i / (real)(gw - 1), (real)j / (real)(gh - 1) }, m, v;
			gp_predict(&g_gp, x, &m, &v);
			out[j * gw + i] = m;
			out[cells + j * gw + i] = (real)sqrt(v);
			out[2 * cells + j * gw + i] = gp_expected_improvement(m, v, incumbent, xi);
		}
	real q[2] = { qu, qv }, m, v;
	gp_predict(&g_gp, q, &m, &v);
	real *e = out + 3 * cells;
	e[0] = m;  e[1] = (real)sqrt(v);  e[2] = gp_expected_improvement(m, v, incumbent, xi);
	e[3] = best;  e[4] = incumbent;
	e[5] = g_gp.length_scale * g_gp.ard_scales[0];
	e[6] = g_gp.length_scale * g_gp.ard_scales[1];
	e[7] = g_gp.noise_variance;
	return total;
}
