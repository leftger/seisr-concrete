//! Shared deterministic triplet-to-CSR sparse matrix builder and DOF slicing helpers
//! producing `femr_solver::SparseCsrMatrix`.

use femr_core::FemrError;
use femr_solver::SparseCsrMatrix;

/// Row-bucketed triplet accumulator building a sorted `SparseCsrMatrix`.
pub(crate) struct TripletCsrAccumulator {
    n_rows: usize,
    n_cols: usize,
    rows: Vec<Vec<(usize, f64)>>,
}

impl TripletCsrAccumulator {
    pub(crate) fn new(n_rows: usize, n_cols: usize) -> Self {
        Self {
            n_rows,
            n_cols,
            rows: vec![Vec::new(); n_rows],
        }
    }

    #[inline]
    pub(crate) fn add(&mut self, row: usize, col: usize, val: f64) {
        if val != 0.0 && row < self.n_rows && col < self.n_cols {
            self.rows[row].push((col, val));
        }
    }

    /// Scatters a dense `N x N` element stiffness matrix into global DOFs `dofs`.
    pub(crate) fn scatter_dense<const N: usize>(
        &mut self,
        dofs: &[usize; N],
        k_elem: &[[f64; N]; N],
    ) {
        for (i, &r) in dofs.iter().enumerate() {
            for (j, &c) in dofs.iter().enumerate() {
                self.add(r, c, k_elem[i][j]);
            }
        }
    }

    pub(crate) fn build(self) -> SparseCsrMatrix {
        let mut row_ptrs = Vec::with_capacity(self.n_rows + 1);
        let mut col_indices = Vec::new();
        let mut values = Vec::new();
        row_ptrs.push(0);

        for (r, mut entries) in self.rows.into_iter().enumerate() {
            entries.sort_by_key(|&(c, _)| c);
            let mut iter = entries.into_iter();
            if let Some((mut cur_col, mut cur_val)) = iter.next() {
                for (c, v) in iter {
                    if c == cur_col {
                        cur_val += v;
                    } else {
                        if cur_val != 0.0 || cur_col == r {
                            col_indices.push(cur_col);
                            values.push(cur_val);
                        }
                        cur_col = c;
                        cur_val = v;
                    }
                }
                if cur_val != 0.0 || cur_col == r {
                    col_indices.push(cur_col);
                    values.push(cur_val);
                }
            }
            row_ptrs.push(col_indices.len());
        }

        SparseCsrMatrix {
            nrows: self.n_rows,
            ncols: self.n_cols,
            row_ptrs,
            col_indices,
            values,
        }
    }
}

/// Extracts the principal submatrix `A[free, free]` and maps global free indices to `[0..free.len())`.
pub(crate) fn extract_free_submatrix(
    mat: &SparseCsrMatrix,
    free_dofs: &[usize],
) -> Result<SparseCsrMatrix, FemrError> {
    let mut g2f = vec![usize::MAX; mat.nrows];
    for (local, &global) in free_dofs.iter().enumerate() {
        if global >= mat.nrows {
            return Err(FemrError::InvalidParameter(format!(
                "free DOF {global} exceeds matrix dim {}",
                mat.nrows
            )));
        }
        g2f[global] = local;
    }

    let nf = free_dofs.len();
    let mut acc = TripletCsrAccumulator::new(nf, nf);
    for (r_local, &r_global) in free_dofs.iter().enumerate() {
        let start = mat.row_ptrs[r_global];
        let end = mat.row_ptrs[r_global + 1];
        for idx in start..end {
            let c_local = g2f[mat.col_indices[idx]];
            if c_local != usize::MAX {
                acc.add(r_local, c_local, mat.values[idx]);
            }
        }
    }
    Ok(acc.build())
}
