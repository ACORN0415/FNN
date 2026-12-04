/******************************************************************************\
* File: KNN_ANN.cpp                                                            *
* K Nearest Neighbour Program                       			               *
* Assume ANN lib allows Self-match                                             *
* Tree construction is fast, search is slow.                                   *
* Date:                                                                        *
*      2017-12-27 removed keyword                                              *
\******************************************************************************/
#include <ANN/ANN.h> // ANN header
#include "pr_queue_k.h"
#include <algorithm>
#include <memory>
#include <vector>
#if defined(_OPENMP) && !defined(ANN_PERF)
#include <omp.h>
#endif
#include <R.h>       // R header

using namespace std;

void Rvector2ANNarray(ANNpointArray data_pts,
      double *data,
      const int n, const int d)
{
	//copy data point address into n x d matrix from d x n R vector column by column 
 	for (int i = 0; i < n; i++) {
		data_pts[i] = data + (size_t) i * d;
	}	 	   	    
} 

namespace {
struct QueryScratch {
    explicit QueryScratch(int neighbors)
        : queue(neighbors), index(neighbors), distance(neighbors) {}

    ANNmin_k queue;
    std::vector<ANNidx> index;
    std::vector<ANNdist> distance;
};

class KDQueries {
public:
    KDQueries(ANNkd_tree &tree, int neighbors, int rows)
        : tree(tree), neighbors(neighbors) {
        int workers = 1;
#if defined(_OPENMP) && !defined(ANN_PERF)
        if (neighbors > 0 && neighbors <= tree.nPoints() && rows >= 256)
            workers = std::min(omp_get_max_threads(), rows);
#endif
        for (int i = 0; i < workers; ++i)
            scratch.emplace_back(new QueryScratch(neighbors));
    }

    template<class Store>
    void search(double *query, int dimension, int begin, int end, const Store &store) {
#if defined(_OPENMP) && !defined(ANN_PERF)
        const int workers = static_cast<int>(scratch.size());
        #pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
#endif
        for (int row = begin; row < end; ++row) {
            int worker = 0;
#if defined(_OPENMP) && !defined(ANN_PERF)
            worker = omp_get_thread_num();
#endif
            auto &work = *scratch[worker];
            tree.annkSearch(query + (size_t) row * dimension, neighbors,
                            work.index.data(), work.distance.data(), 0.0, work.queue);
            store(row, work);
        }
    }

private:
    ANNkd_tree &tree;
    int neighbors;
    std::vector<std::unique_ptr<QueryScratch>> scratch;
};

void sum_log_distances(ANNkd_tree &tree, double *query, int rows, int dimension,
                       int k, int skip, double *out) {
    if (k == 0)
        return;
    // Bound staging storage while retaining the serial summation order.
    const int block = std::max(1, 131072 / k);
    std::vector<double> logs((size_t) std::min(block, rows) * k);
    KDQueries batch(tree, k + skip, rows);
    for (int first = 0; first < rows;) {
        const int end = first + std::min(block, rows - first);
        batch.search(query, dimension, first, end, [&](int row, const QueryScratch &work) {
            double *dest = logs.data() + (size_t) (row - first) * k;
            for (int j = 0; j < k; ++j)
                dest[j] = log(work.distance[j + skip]);
        });
        for (int row = first; row < end; ++row) {
            const double *values = logs.data() + (size_t) (row - first) * k;
            for (int j = 0; j < k; ++j)
                out[j] += values[j];
        }
        first = end;
    }
}
} // namespace

extern "C" {

void get_KNN_brute(double *data, const int *k, const int *dim, const int *n_pts, int *nn_idx, double *nn_dist)
{
	const int	d=*dim;		// Actual Dimension
	const int	n=*n_pts;	// Number of Data points
	const int	K = *k+1;	// Max. num of NN. first one  (itself) will discarded.
	const double		error_bound = 0.0;
	int ptr = 0;

	ANNidxArray		index = new ANNidx[K];		// Near neighbor indices
	ANNdistArray	dist = new ANNdist[K];		// Near neighbor squared distance
    ANNpointArray	data_pts = new ANNpoint[n];
	if(data_pts==NULL) Rf_error("Cannot allocate memroy for data matrix!\n");

	Rvector2ANNarray(data_pts, data, n, d);

	ANNbruteForce	*kd_tree = new ANNbruteForce(data_pts, n, d);

	for(int i = 0; i < n; i++)	// read query points
	{
	    kd_tree->annkSearch(	// search
			data_pts[i],		  // query point
			K,				      // number of near neighbors
			index,				  // nearest neighbors index
			dist,				  // squared distance
			error_bound);		  // error bound

	    for (int j = 1; j < K; j++)      //return result row by row. The first nn is discarded
	    {
	    	nn_dist[ptr] = sqrt(dist[j]);	// unsquare distance
            nn_idx[ptr]  = index[j] + 1;	// put indexes in returned array
			ptr++;
	    } // end inner for
		
/*		//discard self instead of the first nn for get_KNN_kd and get_KNN_brute. Not working
	    for (int j = 0; j < K; j++)      //return result row by row
	    {	
			if(index[j] != i){
				nn_dist[ptr] = sqrt(dist[j]);	// unsquare distance
				nn_idx[ptr]  = index[j] + 1;	// put indexes in returned array
				ptr++;
				nn++;
			}
	    } // end inner for		
*/		
	} // end for

	delete[] index;
	delete[] dist;
	delete kd_tree;
	delete[] data_pts;
	
	annClose();

}//end get_KNN_brute
void get_KNNX_brute(double *data, double* query,
                 int *k, int *dim,
                 int *n_pts, int *m_pts,
                 int *nn_idx, double *nn_dist)
{
	const int				d=*dim;		// Actual Dimension
	const int				n=*n_pts;	// Number of Base Data points
	const int				m=*m_pts;	// Number of Query Data points
	const int				K = *k;		// Max. num of NN
	const double		error_bound = 0.0;

	ANNidxArray		index = new ANNidx[K];		// Near neighbor indices
	ANNdistArray	dist = new ANNdist[K];		// Near neighbor nn_dist
//	ANNpointArray	data_pts  = annAllocPts(n, d);	// Base Data points
//	ANNpointArray	query_pts  = annAllocPts(m, d);	// Query Data points
    ANNpointArray	data_pts  = new ANNpoint[n];
    ANNpointArray	query_pts  = new ANNpoint[m];

	if(data_pts==NULL) Rf_error("Cannot allocate memroy for data matrix!\n");
	if(query_pts==NULL) Rf_error("Cannot allocate memroy for query data matrix!\n");

	//copy data into  matrix from a vector column by column
	Rvector2ANNarray(data_pts, data, n, d);
 	Rvector2ANNarray(query_pts, query, m, d);

	ANNbruteForce	*kd_tree	= new ANNbruteForce(data_pts, n, d);

 	int ptr = 0;
	for(int i = 0; i < m; i++)	// read query points
	{
	    kd_tree->annkSearch(	// search
			query_pts[i],		// query point
			K,				// number of near neighbors
			index,				// nearest neighbors index
			dist,				// squared distance
			error_bound);		// error bound

	    for (int j = 0; j < K; j++)      //return result row by row
	    {
	    	nn_dist[ptr] = sqrt(dist[j]);	// unsquare distance
            nn_idx[ptr]  = index[j] + 1;	// put indexes in returned array
			ptr++;
	    } // end inner for
	} // end for

	delete[] index;
	delete[] dist;
//	delete kd_tree;

//	annDeallocPts(data_pts);
//	annDeallocPts(query_pts);
	delete[] data_pts;
	delete[] query_pts;
	delete kd_tree;


	annClose();

}//end get_KNNX_brute

void get_KNN_kd(double *data, const int *k, const int *dim, const int *n_pts,
                int *nn_idx, double *nn_dist)
{
    const int n = *n_pts, d = *dim, k_out = *k;
    std::vector<ANNpoint> data_pts(n);
    Rvector2ANNarray(data_pts.data(), data, n, d);
    {
        ANNkd_tree tree(data_pts.data(), n, d);
        KDQueries queries(tree, k_out + 1, n);
        queries.search(data, d, 0, n, [&](int row, const QueryScratch &work) {
            const size_t offset = (size_t) row * k_out;
            // Preserve the historical choice to discard the first match.
            for (int j = 0; j < k_out; ++j) {
                nn_dist[offset + j] = sqrt(work.distance[j + 1]);
                nn_idx[offset + j] = work.index[j + 1] + 1;
            }
        });
    }
    annClose();
}

void get_KNNX_kd(double *data, double *query, int *k, int *dim,
                 int *n_pts, int *m_pts, int *nn_idx, double *nn_dist)
{
    const int n = *n_pts, m = *m_pts, d = *dim, K = *k;
    std::vector<ANNpoint> data_pts(n);
    Rvector2ANNarray(data_pts.data(), data, n, d);

    int workers = 1;
#if defined(_OPENMP) && !defined(ANN_PERF)
    if (K > 0 && K <= n && m >= 256)
        workers = std::min(omp_get_max_threads(), m);
#endif
    {
        ANNkd_tree tree(data_pts.data(), n, d);
        std::vector<std::unique_ptr<ANNmin_k>> queues;
        for (int worker = 0; worker < workers; ++worker)
            queues.emplace_back(new ANNmin_k(K));

#if defined(_OPENMP) && !defined(ANN_PERF)
        #pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
#endif
        for (int row = 0; row < m; ++row) {
            int worker = 0;
#if defined(_OPENMP) && !defined(ANN_PERF)
            worker = omp_get_thread_num();
#endif
            const size_t offset = (size_t) row * K;
            tree.annkSearch(query + (size_t) row * d, K, nn_idx + offset,
                            nn_dist + offset, 0.0, *queues[worker]);
            for (int j = 0; j < K; ++j) {
                nn_dist[offset + j] = sqrt(nn_dist[offset + j]);
                ++nn_idx[offset + j];
            }
        }
    }
    annClose();
}

void KNN_MLD_brute(double *data, const int *k, const int *dim,
                const int *n_pts, double *MLD)
//mean of log distances
{
 	//For large dataset, use less memory than returning distances.
	const int				d=*dim;		// Actual Dimension
	const int				n=*n_pts;	// Number of Data points
	const int				K = *k+1;		// Max. num of NN. first one  (itself) will discarded.
	const double		error_bound = 0.0;

	ANNidxArray		index = new ANNidx[K];		// Near neighbor indices
	ANNdistArray	dist = new ANNdist[K];		// Near neighbor squared distance
	ANNpointArray	data_pts  = new ANNpoint[n];
	if(data_pts==NULL) Rf_error("Cannot allocate memroy for data matrix!\n");

	//copy data into n x d matrix from n*d vector column by column
	Rvector2ANNarray(data_pts, data, n, d);

	ANNbruteForce	*kd_tree = new ANNbruteForce(data_pts, n, d);

	for(int i = 0; i < n; i++)	// read query points
	{
	    kd_tree->annkSearch(	// search
			data_pts[i],		// query point
			K,				     // number of near neighbors
			index,				// nearest neighbors index
			dist,				// squared distance
			error_bound);		// error bound

	    for (int j = 0; j < K-1; j++)
	    {
	    	MLD[j] += log(dist[j+1]);  //discard first one (0 distance).
	    } // end inner for
	} // end for

	for (int j = 0; j < K-1; j++)
	{
	  	MLD[j] /= 2*n; //colMeans(log(dnn))
	}

	delete[] index;
	delete[] dist;
	delete kd_tree;
    delete[] data_pts;
	annClose();

}//end KNN_MLD_brute

void KNN_MLD_kd(double *data, const int *k, const int *dim,
                const int *n_pts, double *MLD)
{
    const int n = *n_pts, d = *dim, neighbors = *k;
    std::vector<ANNpoint> data_pts(n);
    Rvector2ANNarray(data_pts.data(), data, n, d);
    {
        ANNkd_tree tree(data_pts.data(), n, d);
        sum_log_distances(tree, data, n, d, neighbors, 1, MLD);
    }
    for (int j = 0; j < neighbors; ++j)
        MLD[j] /= 2 * n;
    annClose();
}

void KL_divergence(double *X, double *Y, const int *k, const int *dim,
                   const int *n_pts, const int *m_pts, double *kl_dive)
{
    const int n = *n_pts, m = *m_pts, d = *dim, neighbors = *k;
    std::vector<ANNpoint> X_pts(n), Y_pts(m);
    Rvector2ANNarray(X_pts.data(), X, n, d);
    Rvector2ANNarray(Y_pts.data(), Y, m, d);

    std::vector<double> XX(neighbors), XY(neighbors);
    {
        ANNkd_tree tree(Y_pts.data(), m, d);
        sum_log_distances(tree, X, n, d, neighbors, 0, XY.data());
    }
    {
        ANNkd_tree tree(X_pts.data(), n, d);
        sum_log_distances(tree, X, n, d, neighbors, 1, XX.data());
    }
    annClose();

    for (int j = 0; j < neighbors; ++j)
        kl_dive[j] = log(double(m) / n) + d * (XY[j] - XX[j]) / 2 / n;
}

void KL_dist(double *X, double *Y, const int *k, const int *dim,
             const int *n_pts, const int *m_pts, double *kl_dist)
{
    const int n = *n_pts, m = *m_pts, d = *dim, neighbors = *k;
    std::vector<ANNpoint> X_pts(n), Y_pts(m);
    Rvector2ANNarray(X_pts.data(), X, n, d);
    Rvector2ANNarray(Y_pts.data(), Y, m, d);

    std::vector<double> XX(neighbors), XY(neighbors), YX(neighbors), YY(neighbors);
    {
        ANNkd_tree tree(X_pts.data(), n, d);
        sum_log_distances(tree, Y, m, d, neighbors, 0, YX.data());
        sum_log_distances(tree, X, n, d, neighbors, 1, XX.data());
    }
    {
        ANNkd_tree tree(Y_pts.data(), m, d);
        sum_log_distances(tree, X, n, d, neighbors, 0, XY.data());
        sum_log_distances(tree, Y, m, d, neighbors, 1, YY.data());
    }
    annClose();

    for (int j = 0; j < neighbors; ++j)
        kl_dist[j] = d * (YX[j] / m + XY[j] / n - XX[j] / n - YY[j] / m) / 2;
}

}//end extern

