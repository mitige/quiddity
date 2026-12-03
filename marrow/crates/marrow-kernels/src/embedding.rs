//! Token embedding forward and deterministic CSR-bucketed backward.

use super::*;

pub struct EmbeddingCsr {
    pub unique_ids: CudaSlice<i32>,
    pub offsets: CudaSlice<i32>,
    pub positions: CudaSlice<i32>,
    pub num_unique: usize,
}

impl EmbeddingCsr {
    pub fn build(env: &CudaEnv, tokens: &[i32], vocab_size: usize) -> Result<Self> {
        let mut buckets: BTreeMap<i32, Vec<i32>> = BTreeMap::new();
        for (pos, &tok) in tokens.iter().enumerate() {
            if tok >= 0 && (tok as usize) < vocab_size {
                buckets.entry(tok).or_default().push(pos as i32);
            }
        }
        let mut unique_ids = Vec::with_capacity(buckets.len());
        let mut offsets = Vec::with_capacity(buckets.len() + 1);
        let mut positions = Vec::with_capacity(tokens.len());
        offsets.push(0i32);
        for (tok, pos_list) in buckets {
            unique_ids.push(tok);
            positions.extend_from_slice(&pos_list);
            offsets.push(positions.len() as i32);
        }
        let num_unique = unique_ids.len();
        if num_unique == 0 {
            unique_ids.push(0);
            offsets.push(0);
            positions.push(0);
        }
        Ok(Self {
            unique_ids: env.stream.clone_htod(&unique_ids)?,
            offsets: env.stream.clone_htod(&offsets)?,
            positions: env.stream.clone_htod(&positions)?,
            num_unique,
        })
    }
}

impl KernelBank {
    pub fn embedding_fwd(
        &self,
        env: &CudaEnv,
        table: &CudaSlice<f32>,
        tokens: &CudaSlice<i32>,
        out: &mut CudaSlice<f32>,
        n: usize,
        d: usize,
        v: usize,
    ) -> Result<()> {
        let cfg = LaunchConfig::for_num_elems((n * d) as u32);
        let (ni, di, vi) = (n as i32, d as i32, v as i32);
        unsafe {
            env.stream
                .launch_builder(&self.embedding_fwd)
                .arg(table)
                .arg(tokens)
                .arg(out)
                .arg(&ni)
                .arg(&di)
                .arg(&vi)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn embedding_bwd_csr(
        &self,
        env: &CudaEnv,
        dout: &CudaSlice<f32>,
        csr: &EmbeddingCsr,
        dtable: &mut CudaSlice<f32>,
        d: usize,
    ) -> Result<()> {
        if csr.num_unique == 0 {
            return Ok(());
        }
        let block = next_pow2_capped(d, 256);
        let cfg = LaunchConfig {
            grid_dim: (csr.num_unique as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let (ui, di) = (csr.num_unique as i32, d as i32);
        unsafe {
            env.stream
                .launch_builder(&self.embedding_bwd_csr)
                .arg(dout)
                .arg(&csr.unique_ids)
                .arg(&csr.offsets)
                .arg(&csr.positions)
                .arg(dtable)
                .arg(&ui)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn embedding_fwd_bf16<T: DevicePtr<bf16>, Tok: DevicePtr<i32>, O: DevicePtrMut<bf16>>(
        &self,
        env: &CudaEnv,
        table: &T,
        tokens: &Tok,
        out: &mut O,
        n: usize,
        d: usize,
        v: usize,
    ) -> Result<()> {
        if n == 0 || d == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig::for_num_elems((n * d) as u32);
        let (ni, di, vi) = (n as i32, d as i32, v as i32);
        let (tp, _gt) = table.device_ptr(&env.stream);
        let (tokp, _gtok) = tokens.device_ptr(&env.stream);
        let (op, _go) = out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.embedding_fwd_bf16)
                .arg(&tp)
                .arg(&tokp)
                .arg(&op)
                .arg(&ni)
                .arg(&di)
                .arg(&vi)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn embedding_bwd_bf16_to_f32<DOut: DevicePtr<bf16>, DT: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        dout: &DOut,
        csr: &EmbeddingCsr,
        dtable: &mut DT,
        d: usize,
    ) -> Result<()> {
        if csr.num_unique == 0 || d == 0 {
            return Ok(());
        }
        let block = next_pow2_capped(d, 256);
        let cfg = LaunchConfig {
            grid_dim: (csr.num_unique as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let (ui, di) = (csr.num_unique as i32, d as i32);
        let (dp, _gd) = dout.device_ptr(&env.stream);
        let (dtp, _gdt) = dtable.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.embedding_bwd_csr_bf16_to_f32)
                .arg(&dp)
                .arg(&csr.unique_ids)
                .arg(&csr.offsets)
                .arg(&csr.positions)
                .arg(&dtp)
                .arg(&ui)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }
}
