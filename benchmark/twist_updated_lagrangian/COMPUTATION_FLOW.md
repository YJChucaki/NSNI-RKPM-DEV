# 方柱扭转算例计算流程

下图对应当前 `main/run_twist.py` 和 `src` 实现。活动计算路径不经过旧的
`rkpm3d_common` 或 `updated_lagrangian_from_centered_geometry`。

```mermaid
flowchart TD
    CLI[命令行参数] --> CFG[CaseConfig<br/>msh 路径、方法、转角、增量与容差]
    CFG --> SETUP[build_setup]

    subgraph PRE[预处理与离散：src]
        BOX[read_msh → MeshData<br/>校验均匀 Cartesian 节点<br/>推导中心积分点、体积与二阶矩]
        MODEL[build_model<br/>ComputationalModel<br/>z_min / z_max DirichletCondition]
        RKPM[RKPM3D.evaluate<br/>积分点与节点上的 phi、grad phi、hess phi]
        MAT[UpdatedLagrangianNeoHookean<br/>mu、kappa]
        ASM[UpdatedLagrangianRKPMAssembler<br/>taichi_cpu / taichi_cuda]
        BC[build_rkpm_dirichlet_constraints<br/>ULPenaltyConstraints<br/>NonlinearConstraintHandler]
        BOX --> MODEL --> RKPM
        RKPM --> ASM
        MAT --> ASM
        MODEL --> BC
        RKPM --> BC
    end

    SETUP --> BOX
    ASM --> READY[TwistSetup]
    BC --> READY
    READY --> INIT[continue_rotation<br/>u=0, lambda=0, 初始化 Delta lambda]
    INIT --> TRIAL[生成 lambda_trial<br/>并外推初始位移]
    TRIAL --> SEG[solve_load_segment]
    SEG --> NEWTON[UpdatedLagrangianNewtonSolver]

    subgraph NR[单个载荷段的 Newton 迭代]
        RES[Taichi 装配内部力、残量、J 与能量<br/>叠加罚约束残量]
        CONV{相对残量收敛?}
        TAN[装配一致切线<br/>NIRKPM：Taichi 标准切线<br/>NSRKPM/DEV：Taichi 残量 + src 高阶稳定切线]
        REDUCE[K + alpha C^T C<br/>约化自由自由度系统]
        PARDISO[PardisoLinearSystemSolver<br/>求解 K_ff Delta u_f = -R_f]
        LS[Armijo 线搜索<br/>Taichi 试算并要求 J > 0]
        UPDATE[更新自由自由度系数]
        RES --> CONV
        CONV -- 否 --> TAN --> REDUCE --> PARDISO --> LS --> UPDATE --> RES
    end

    NEWTON --> RES
    CONV -- 是 --> ACCEPT[接受载荷步<br/>保存 LoadState，放大下一增量]
    LS -- 失败 --> REJECT[拒绝载荷步<br/>Delta lambda 减半]
    REJECT --> MINSTEP{小于最小增量?}
    MINSTEP -- 否 --> TRIAL
    MINSTEP -- 是 --> FAIL[终止并报告不收敛]
    ACCEPT --> FINAL{lambda = 1?}
    FINAL -- 否 --> TRIAL
    FINAL -- 是 --> RECOVER[recover_state<br/>恢复节点/IP 位移、F、J、Cauchy 应力、压力与能量]
    RECOVER --> POST[save_case_result]
    POST --> FILES[fields.npz / summary.json<br/>Newton 与扭矩 CSV<br/>VTU + PVD 时序 / PNG 云图]
```

## 后端职责

| 环节 | 当前实现 |
|---|---|
| 网格与模型构建 | `.msh` → `read_msh` → `MeshData` → `NodalIntegrationData` |
| RKPM 近似 | `src/approximation/meshfree` |
| 标准项残量与一致切线 | Taichi |
| NSRKPM / NSRKPMDEV 稳定项残量 | Taichi |
| NSRKPM / NSRKPMDEV 高阶一致稳定切线 | `src/assemble/updated_lagrangian.py` 参考实现 |
| Newton 线性增量 | PARDISO (`pypardiso`) |
| 场恢复与 VTU 输出 | `src/postprocessing`、`src/data_io` |

## 极限转角搜索流程

`run_twist_limit_search.py` 在同一平衡路径上逐步增加实际转角。某次试算
不满足残差、PARDISO、线搜索、有限性、Jacobian 或边界误差判据时，角度
增量减半并从最后收敛状态重试。若最小增量仍失败，则输出最后收敛角与
首次失败角构成的极限区间；若到达搜索上限仍收敛，只报告上限截断。

```mermaid
flowchart LR
    A[最后收敛状态] --> B[增加实际转角]
    B --> C[Taichi + PARDISO Newton]
    C --> D{全部收敛判据通过?}
    D -- 是 --> E[接受状态并输出 VTU]
    E --> F{达到搜索上限?}
    F -- 否 --> B
    F -- 是 --> G[angle_cap_reached<br/>不宣称找到极限]
    D -- 否 --> H{当前增量 <= 最小增量?}
    H -- 否 --> I[角度增量减半]
    I --> B
    H -- 是 --> J[limit_found<br/>输出收敛/失败角区间]
```
