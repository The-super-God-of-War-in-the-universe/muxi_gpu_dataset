import json
import re

def extract_gpu_qna(raw_json_path, output_qna_path):
    """完全适配JSON结构：每个文件仅含'contents'字段，无metadata"""
    with open(raw_json_path, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)
    
    qna_list = []

    for md_filename, md_info in raw_data.items():
        # 1. 提取内容（根据结构，内容字段是'contents'）
        if 'contents' not in md_info:
            print(f"⚠️ 警告：{md_filename}中无'contents'字段，跳过")
            continue
        content = md_info['contents']  # 核心：获取章节HTML内容

        # 2. 从文件名提取章节信息（无metadata，用文件名解析）
        # 示例：md_filename = "ch16Chapter16" → 章节名 = "ch16"，来源 = "PMPP教材-ch16"
        if 'ch' in md_filename:
            # 提取"ch+数字"作为章节标识（如ch16Chapter16 → ch16）
            chapter_match = re.search(r'ch(\d+)', md_filename, re.I)
            if chapter_match:
                chapter = f"ch{chapter_match.group(1)}"  # 如ch16、ch13
            else:
                chapter = md_filename  # 若无法提取，用完整文件名
        else:
            chapter = md_filename
        source = f"PMPP教材-{chapter}"  # 生成来源信息

        # --------------------------
        # 按章节提取知识点（核心逻辑）
        # --------------------------
        # 基础章节（ch1-ch3）：CUDA入门
        if chapter in ['ch1', 'ch2', 'ch3']:
            # GPU与CPU的区别
            if 'CPU' in content and 'GPU' in content and ('区别' in content or 'difference' in content):
                qna_list.append({
                    "question": f"GPU与CPU在硬件设计上的核心区别是什么？为什么GPU更适合并行计算？（参考{chapter}）",
                    "answer": "1. 硬件结构：CPU核心少（8-64核）、缓存大，侧重低延迟；GPU核心多（沐曦MX1含数千计算单元）、缓存小，侧重大规模并行。2. 并行模式：CPU适合复杂串行任务，GPU通过SIMT架构支持数万线程同时执行，适合数据并行（如矩阵乘法）。3. 沐曦适配：沐曦MX1并行吞吐量是同级别CPU的10-100倍。",
                    "tag": ["GPU基础", "异构计算", "基础题"],
                    "source": source
                })

            # 核函数基本概念
            if '__global__' in content and ('核函数' in content or 'kernel' in content):
                qna_list.append({
                    "question": f"CUDA核函数的声明关键字是什么？调用时需指定哪些参数？（参考{chapter}）",
                    "answer": "1. 声明关键字：__global__，用于标记在GPU上执行的函数。2. 调用参数：需通过<<<grid维度, block维度>>>指定线程网格（线程块数量）和线程块（单块线程数）。3. 沐曦适配：沐曦MX1单块最大1024线程，推荐block维度设为256。",
                    "tag": ["核函数", "CUDA语法", "基础题"],
                    "source": source
                })
            
            # 新增：核函数限制与特性
            if ('核函数' in content or 'kernel' in content) and ('限制' in content or 'limitation' in content or '特性' in content):
                qna_list.append({
                    "question": f"CUDA核函数有哪些主要限制和特性？（参考{chapter}）",
                    "answer": "1. 返回类型限制：必须是void。2. 调用限制：只能在主机代码中直接调用，GPU代码需通过动态并行调用。3. 特性：支持可变参数，有启动开销，适合执行大量并行计算。4. 沐曦适配：沐曦MX1优化了内核启动开销，提升小任务性能。",
                    "tag": ["核函数", "CUDA语法", "基础题"],
                    "source": source
                })
            
            # CUDA线程组织
            if ('thread' in content or '线程' in content) and ('block' in content or '块' in content):
                qna_list.append({
                    "question": f"CUDA的线程层次结构是怎样的？threadIdx和blockIdx的作用是什么？（参考{chapter}）",
                    "answer": "1. 层次结构：CUDA线程组织为grid-block-thread三级结构，一个grid包含多个block，一个block包含多个thread。2. 索引作用：threadIdx用于定位block内的线程，blockIdx用于定位grid内的block。3. 沐曦适配：沐曦MX1支持最大1024×1024×64的grid维度，满足大规模并行需求。",
                    "tag": ["线程组织", "CUDA架构", "基础题"],
                    "source": source
                })
            
            # 新增：线程块大小选择
            if ('线程块' in content or 'block size' in content) and ('选择' in content or 'select' in content):
                qna_list.append({
                    "question": f"如何选择合适的CUDA线程块大小？有哪些影响因素？（参考{chapter}）",
                    "answer": "1. 主要影响：计算资源利用率、内存占用、分支发散。2. 选择策略：通常为32的倍数，常用大小有128、256、512。3. 沐曦适配：沐曦MX1每个SM可支持32个线程块，推荐根据算法特性选择256或512线程块。",
                    "tag": ["线程块", "性能优化", "基础题"],
                    "source": source
                })
            
            # SIMT架构
            if ('SIMT' in content or '单指令多线程' in content) and ('warp' in content or '束' in content):
                qna_list.append({
                    "question": f"什么是SIMT架构？warp在其中扮演什么角色？（参考{chapter}）",
                    "answer": "1. SIMT定义：单指令多线程架构，同一个warp中的线程执行相同指令但处理不同数据。2. Warp作用：GPU的基本执行单元，由32个线程组成，线程束内线程同步无需额外开销。3. 沐曦适配：沐曦MX1 warp size为32，设计代码时应考虑线程束分化问题。",
                    "tag": ["SIMT", "线程束", "基础题"],
                    "source": source
                })
            
            # 新增：线程束分化
            if ('线程束分化' in content or 'warp divergence' in content):
                qna_list.append({
                    "question": f"什么是线程束分化？如何避免它？（参考{chapter}）",
                    "answer": "1. 定义：当一个warp内的线程执行不同路径时，会导致串行执行，降低性能。2. 避免方法：使用统一的控制流，避免分支，或确保同一warp内的线程走相同分支。3. 沐曦适配：沐曦MX1编译器会尝试优化分支，开发者应尽量减少线程间的条件差异。",
                    "tag": ["线程束分化", "性能优化", "基础题"],
                    "source": source
                })
            
            # CUDA编程模型
            if ('编程模型' in content or 'programming model' in content) and ('host' in content or 'device' in content):
                qna_list.append({
                    "question": f"CUDA编程模型的核心概念是什么？Host和Device分别指什么？（参考{chapter}）",
                    "answer": "1. 核心概念：异构编程模型，将计算任务分配给CPU和GPU协同执行。2. Host指CPU及其内存，负责程序控制和数据传输；Device指GPU及其内存，负责并行计算。3. 沐曦适配：沐曦MX1通过统一内存管理简化数据传输，提升开发效率。",
                    "tag": ["CUDA编程模型", "异构计算", "基础题"],
                    "source": source
                })
            
            # CUDA内存模型基础
            if ('内存模型' in content or 'memory model' in content) and ('global' in content or '全局' in content):
                qna_list.append({
                    "question": f"CUDA内存模型包含哪些主要类型？各有什么特点？（参考{chapter}）",
                    "answer": "1. 主要类型：全局内存、共享内存、常量内存、纹理内存、局部内存。2. 特点：全局内存容量大但访问慢；共享内存速度快但容量小；常量内存适合频繁访问的只读数据。3. 沐曦适配：沐曦MX1优化了内存层次结构，提升数据访问效率。",
                    "tag": ["内存模型", "CUDA架构", "基础题"],
                    "source": source
                })
            
            # 新增：CUDA运行时API
            if ('运行时API' in content or 'runtime API' in content) and ('cuda' in content):
                qna_list.append({
                    "question": f"CUDA运行时API的主要功能是什么？如何初始化CUDA环境？（参考{chapter}）",
                    "answer": "1. 主要功能：管理设备、内存分配、数据传输、内核启动等。2. 初始化方法：无需显式初始化，首次调用API时自动初始化。3. 设备选择：使用cudaSetDevice()选择特定GPU。4. 沐曦适配：沐曦MX1支持CUDA运行时API，接口完全兼容。",
                    "tag": ["CUDA API", "运行时", "基础题"],
                    "source": source
                })
            
            # 新增：__device__和__host__函数
            if ('__device__' in content or '__host__' in content):
                qna_list.append({
                    "question": f"CUDA中__device__和__host__修饰符的作用是什么？（参考{chapter}）",
                    "answer": "1. __device__：标记在GPU上执行的函数，只能从GPU代码调用。2. __host__：标记在CPU上执行的函数，默认修饰符。3. 组合使用：__host__ __device__可使函数同时在CPU和GPU上编译运行。4. 沐曦适配：沐曦MX1支持所有函数修饰符，功能完全一致。",
                    "tag": ["函数修饰符", "CUDA语法", "基础题"],
                    "source": source
                })

        # 内存章节（ch4-ch5）：内存优化
        if chapter in ['ch4', 'ch5']:
            # 共享内存作用
            if '__shared__' in content and ('共享内存' in content or 'shared memory' in content):
                qna_list.append({
                    "question": f"CUDA共享内存的主要作用是什么？使用时为何需要同步？（参考{chapter}）",
                    "answer": "1. 作用：线程块内共享的高速内存，访问延迟仅为全局内存的1/20，用于减少全局内存访问。2. 同步原因：需用__syncthreads()确保所有线程加载完数据，避免数据竞争。3. 沐曦适配：沐曦MX1单SM共享内存64KB，需控制数组大小。",
                    "tag": ["共享内存", "内存优化", "基础题"],
                    "source": source
                })
            
            # 新增：共享内存Bank冲突
            if ('共享内存' in content or 'shared memory' in content) and ('Bank' in content or 'bank' in content or '冲突' in content):
                qna_list.append({
                    "question": f"什么是共享内存Bank冲突？如何避免？（参考{chapter}）",
                    "answer": "1. 定义：当多个线程同时访问同一bank中的不同位置时，会导致序列化访问。2. 避免方法：使用填充技术（padding），或改变访问模式，使线程访问不同bank。3. 沐曦适配：沐曦MX1共享内存有32个bank，bank宽度为4字节，需注意避免模32的索引访问。",
                    "tag": ["Bank冲突", "共享内存", "基础题"],
                    "source": source
                })
            
            # 全局内存访问优化
            if ('全局内存' in content or 'global memory' in content) and ('合并' in content or 'coalesced' in content):
                qna_list.append({
                    "question": f"什么是内存合并访问？如何优化全局内存访问模式？（参考{chapter}）",
                    "answer": "1. 合并访问：当一个warp的线程访问连续对齐的内存地址时，GPU可以合并这些访问为更少的事务。2. 优化方法：使用连续的内存布局，避免非对齐访问，合理使用数组索引计算。3. 沐曦适配：沐曦MX1支持128字节的内存事务，推荐按32字节对齐访问。",
                    "tag": ["内存访问", "合并访问", "基础题"],
                    "source": source
                })
            
            # 新增：统一内存
            if ('统一内存' in content or 'Unified Memory' in content):
                qna_list.append({
                    "question": f"CUDA统一内存的工作原理是什么？有什么优缺点？（参考{chapter}）",
                    "answer": "1. 工作原理：创建单个内存空间，自动在CPU和GPU之间迁移数据。2. 优点：简化编程，无需显式管理数据传输。3. 缺点：可能存在页错误和数据迁移开销。4. 沐曦适配：沐曦MX1优化了统一内存迁移策略，减少访问延迟。",
                    "tag": ["统一内存", "内存管理", "基础题"],
                    "source": source
                })
            
            # 内存带宽计算
            if ('带宽' in content or 'bandwidth' in content) and ('计算' in content or 'compute' in content):
                qna_list.append({
                    "question": f"如何计算GPU内存带宽？内存带宽对性能有什么影响？（参考{chapter}）",
                    "answer": "1. 计算方法：带宽(GB/s) = 内存频率(MHz) × 内存位宽(bit) × 通道数 ÷ 8。2. 性能影响：内存带宽决定数据传输速度，是许多并行算法的性能瓶颈。3. 沐曦适配：沐曦MX1内存带宽高达512GB/s，适合数据密集型计算。",
                    "tag": ["内存带宽", "性能优化", "基础题"],
                    "source": source
                })
            
            # 新增：内存访问模式
            if ('内存访问' in content or 'memory access' in content) and ('模式' in content or 'pattern' in content):
                qna_list.append({
                    "question": f"CUDA中常见的内存访问模式有哪些？如何根据算法选择？（参考{chapter}）",
                    "answer": "1. 常见模式：合并访问、随机访问、广播访问、跨步访问。2. 选择策略：数据并行算法使用合并访问，查找表使用广播访问。3. 沐曦适配：沐曦MX1对合并访问优化最好，设计算法时应优先考虑。",
                    "tag": ["内存访问模式", "算法优化", "基础题"],
                    "source": source
                })
            
            # 常量内存与缓存
            if ('常量内存' in content or 'constant memory' in content) and ('缓存' in content or 'cache' in content):
                qna_list.append({
                    "question": f"CUDA常量内存的特点是什么？适用于哪些场景？（参考{chapter}）",
                    "answer": "1. 特点：只读内存，有专用缓存，访问延迟低，同一warp内线程访问相同地址时效率最高。2. 适用场景：存储内核执行过程中不变的数据，如查找表、滤波系数等。3. 沐曦适配：沐曦MX1常量内存缓存优化，提升广播访问效率。",
                    "tag": ["常量内存", "缓存优化", "基础题"],
                    "source": source
                })
            
            # 内存布局优化
            if ('内存布局' in content or 'memory layout' in content) and ('优化' in content or 'optimize' in content):
                qna_list.append({
                    "question": f"如何优化多维数组的内存布局以提升GPU访问性能？（参考{chapter}）",
                    "answer": "1. 优化策略：使用行优先(row-major)布局，确保连续访问；对大型矩阵使用分块布局。2. 实现方法：对于二维数组，按行存储，访问时避免跨行跳跃。3. 沐曦适配：沐曦MX1支持向量加载指令，配合优化的内存布局可提升吞吐量。",
                    "tag": ["内存布局", "数组优化", "基础题"],
                    "source": source
                })
            
            # 新增：局部内存
            if ('局部内存' in content or 'local memory' in content):
                qna_list.append({
                    "question": f"什么是CUDA局部内存？在什么情况下会使用它？（参考{chapter}）",
                    "answer": "1. 定义：编译器为每个线程分配的私有内存，实际存储在全局内存中。2. 使用情况：当寄存器不足，或变量无法确定地址时。3. 性能特点：访问延迟高，应尽量避免使用。4. 沐曦适配：沐曦MX1编译器会尽量将变量保存在寄存器中，减少局部内存使用。",
                    "tag": ["局部内存", "内存管理", "基础题"],
                    "source": source
                })
            
            # 新增：纹理内存
            if ('纹理内存' in content or 'texture memory' in content):
                qna_list.append({
                    "question": f"CUDA纹理内存的特点和适用场景是什么？（参考{chapter}）",
                    "answer": "1. 特点：只读内存，有专用缓存，支持2D/3D数据访问模式和各种寻址模式。2. 适用场景：图像处理、体数据渲染、查找表等。3. 优化特性：支持缓存、线性和最近邻过滤、地址边界处理。4. 沐曦适配：沐曦MX1优化了纹理内存访问模式，适合AI推理中的特征提取。",
                    "tag": ["纹理内存", "内存优化", "基础题"],
                    "source": source
                })
        
        # 浮点数章节（ch6）：数值计算
        if chapter == 'ch6':
            # 浮点数表示
            if ('浮点' in content or 'floating' in content) and ('表示' in content or 'representation' in content):
                qna_list.append({
                    "question": f"IEEE 754浮点数标准如何表示单精度和双精度浮点数？（参考{chapter}）",
                    "answer": "1. 单精度(32位)：1位符号位，8位指数，23位尾数；双精度(64位)：1位符号位，11位指数，52位尾数。2. 表示范围：单精度约±10^-38到±10^38，双精度约±10^-308到±10^308。3. 沐曦适配：沐曦MX1支持FP32和FP64混合精度计算，平衡精度和性能。",
                    "tag": ["浮点数", "数值计算", "基础题"],
                    "source": source
                })
            
            # 新增：特殊值处理
            if ('特殊值' in content or 'special value' in content) and ('NaN' in content or '无穷' in content):
                qna_list.append({
                    "question": f"IEEE 754浮点数标准中的特殊值有哪些？如何处理？（参考{chapter}）",
                    "answer": "1. 特殊值：正无穷、负无穷、NaN(非数)。2. 产生情况：除以零产生无穷，无效操作产生NaN。3. 处理方法：使用isnan()和isinf()函数检测。4. 沐曦适配：沐曦MX1完全支持IEEE 754特殊值处理，保持数值一致性。",
                    "tag": ["特殊值", "浮点数", "基础题"],
                    "source": source
                })
            
            # 浮点数精度
            if ('精度' in content or 'precision' in content) and ('误差' in content or 'error' in content):
                qna_list.append({
                    "question": f"浮点数计算中的精度问题有哪些？如何减少舍入误差？（参考{chapter}）",
                    "answer": "1. 主要问题：舍入误差、下溢、上溢、消去误差。2. 减少方法：使用Kahan求和算法，避免大数和小数相加，合理选择数据类型。3. 沐曦适配：沐曦MX1支持TF32格式，在保持FP32精度的同时提升计算速度。",
                    "tag": ["精度问题", "数值稳定性", "基础题"],
                    "source": source
                })
            
            # 新增：混合精度计算
            if ('混合精度' in content or 'mixed precision' in content):
                qna_list.append({
                    "question": f"什么是混合精度计算？在GPU编程中有什么优势？（参考{chapter}）",
                    "answer": "1. 定义：在计算中同时使用不同精度的浮点数。2. 优势：减少内存使用，提升计算吞吐量，降低功耗。3. 实现方法：使用FP16进行大部分计算，关键步骤保留FP32精度。4. 沐曦适配：沐曦MX1 Tensor Core支持FP16加速，可提升性能2-4倍。",
                    "tag": ["混合精度", "性能优化", "基础题"],
                    "source": source
                })
            
            # GPU浮点数性能
            if ('浮点性能' in content or 'floating performance' in content) and ('吞吐量' in content or 'throughput' in content):
                qna_list.append({
                    "question": f"GPU的浮点计算性能如何衡量？FP32和FP64性能有何差异？（参考{chapter}）",
                    "answer": "1. 衡量指标：FLOPS(每秒浮点运算次数)，包括单精度(FP32)和双精度(FP64)。2. 性能差异：GPU的FP32性能通常是FP64的2-32倍，取决于架构设计。3. 沐曦适配：沐曦MX1的FP32吞吐量可达256 TFLOPS，满足AI训练需求。",
                    "tag": ["浮点性能", "性能评估", "基础题"],
                    "source": source
                })

        # 矩阵乘/卷积章节（ch7）：并行优化
        if chapter == 'ch7':
            # 分块矩阵乘法
            if ('矩阵乘' in content or 'matrix multiplication' in content) and ('分块' in content or 'tiling' in content):
                qna_list.append({
                    "question": f"分块（Tiling）如何优化CUDA矩阵乘法？（参考{chapter}）",
                    "answer": "1. 核心思想：将大矩阵划分为子块，通过共享内存复用子块数据，减少全局内存访问。2. 步骤：划分16×16子块→加载子块到共享内存→计算子块内积。3. 沐曦适配：16×16分块适配沐曦MX1 warp size，提升SM利用率。",
                    "tag": ["矩阵乘法", "分块优化", "基础题"],
                    "source": source
                })
            
            # 新增：矩阵乘法优化技巧
            if ('矩阵乘法' in content or 'GEMM' in content) and ('优化' in content or 'optimize' in content):
                qna_list.append({
                    "question": f"CUDA矩阵乘法(GEMM)有哪些高级优化技巧？（参考{chapter}）",
                    "answer": "1. 多级分块：使用全局内存分块、共享内存分块、寄存器分块的多级结构。2. 向量化：使用vector data type提升内存访问效率。3. 预取：使用__ldg()指令预取数据。4. 沐曦适配：沐曦MX1支持Tensor Core加速矩阵乘，可使用tl.dot()指令。",
                    "tag": ["矩阵乘法", "高级优化", "加分题"],
                    "source": source
                })
            
            # 卷积算法
            if ('卷积' in content or 'convolution' in content) and ('算法' in content or 'algorithm' in content):
                qna_list.append({
                    "question": f"CUDA中实现卷积操作的基本算法有哪些？各有什么优缺点？（参考{chapter}）",
                    "answer": "1. 基本算法：直接卷积、分块卷积、FFT卷积。2. 优缺点：直接卷积实现简单但效率低；分块卷积利用共享内存提升性能；FFT卷积适合大卷积核。3. 沐曦适配：沐曦MX1针对卷积操作提供专用指令，加速AI推理过程。",
                    "tag": ["卷积算法", "图像处理", "基础题"],
                    "source": source
                })
            
            # 新增：Winograd卷积
            if ('Winograd' in content or 'Winograd卷积' in content):
                qna_list.append({
                    "question": f"Winograd卷积算法的原理是什么？相比传统卷积有什么优势？（参考{chapter}）",
                    "answer": "1. 核心原理：通过线性变换减少乘法操作次数。2. 优势：对于3×3卷积核，可减少约2.25倍的乘法次数。3. 实现：使用预先计算的变换矩阵，将卷积转换为点积操作。4. 沐曦适配：沐曦MX1针对Winograd算法优化了内存访问模式，提升性能。",
                    "tag": ["Winograd", "卷积优化", "加分题"],
                    "source": source
                })
            
            # 边界条件处理
            if ('边界条件' in content or 'boundary condition' in content) and ('幽灵单元' in content or 'halo' in content):
                qna_list.append({
                    "question": f"卷积计算中的边界条件如何处理？幽灵单元的作用是什么？（参考{chapter}）",
                    "answer": "1. 处理方法：零填充、边界复制、镜像填充等。2. 幽灵单元：在分块计算中，为每个子块加载额外的边界数据，避免边界检查带来的性能损失。3. 沐曦适配：沐曦MX1共享内存足够大，可高效存储幽灵单元数据。",
                    "tag": ["边界条件", "卷积优化", "基础题"],
                    "source": source
                })
            
            # 矩阵转置优化
            if ('矩阵转置' in content or 'matrix transpose' in content) and ('优化' in content or 'optimize' in content):
                qna_list.append({
                    "question": f"如何在CUDA中高效实现矩阵转置？主要优化策略是什么？（参考{chapter}）",
                    "answer": "1. 基本方法：使用共享内存进行分块转置，避免非合并的全局内存访问。2. 优化策略：分块大小选择(如32×32)，使用对角线交换减少bank冲突，异步内存传输。3. 沐曦适配：沐曦MX1支持快速共享内存访问，可进一步提升转置性能。",
                    "tag": ["矩阵转置", "内存访问", "基础题"],
                    "source": source
                })
            
            # 新增：FFT在GPU上的实现
            if ('FFT' in content or '快速傅里叶变换' in content) and ('GPU' in content):
                qna_list.append({
                    "question": f"如何在GPU上高效实现FFT？有哪些性能优化点？（参考{chapter}）",
                    "answer": "1. 实现方法：使用CUFFT库或自定义Cooley-Tukey算法。2. 优化策略：使用共享内存进行局部计算，利用蝴蝶操作的并行性，优化内存访问模式。3. 数据格式：复数数据使用结构体或分离的实部虚部。4. 沐曦适配：沐曦MX1提供优化的FFT库，支持批量FFT计算。",
                    "tag": ["FFT", "并行算法", "加分题"],
                    "source": source
                })

        # 新增：其他章节支持（ch8-ch12）
        if chapter in ['ch8', 'ch9', 'ch10', 'ch11', 'ch12']:
            # 并行模式相关规则
            if ('并行模式' in content or 'parallel pattern' in content):
                qna_list.append({
                    "question": f"GPU编程中的常见并行模式有哪些？如何选择适合的模式？（参考{chapter}）",
                    "answer": "1. 常见模式：数据并行、任务并行、流水线并行、分治并行。2. 选择依据：数据依赖关系、计算粒度、负载均衡。3. 沐曦适配：沐曦MX1对数据并行优化最好，推荐优先考虑数据并行模式。",
                    "tag": ["并行模式", "算法设计", "基础题"],
                    "source": source
                })
            
            # 规约算法
            if ('规约' in content or 'reduction' in content) and ('算法' in content or 'algorithm' in content):
                qna_list.append({
                    "question": f"CUDA中如何实现高效的规约算法？有哪些优化技巧？（参考{chapter}）",
                    "answer": "1. 基本方法：使用树状归约结构，通过多次同步和减半操作完成。2. 优化技巧：使用共享内存，避免分支分化，使用warp shuffle指令。3. 沐曦适配：沐曦MX1支持__shfl_down_sync()指令，可进一步优化规约性能。",
                    "tag": ["规约算法", "并行计算", "基础题"],
                    "source": source
                })
            
            # 排序算法
            if ('排序' in content or 'sort' in content) and ('GPU' in content):
                qna_list.append({
                    "question": f"GPU上常见的并行排序算法有哪些？各有什么特点？（参考{chapter}）",
                    "answer": "1. 常见算法：快速排序、归并排序、基数排序、比特onic排序。2. 特点：基数排序和比特onic排序并行性好，适合GPU实现。3. 沐曦适配：沐曦MX1提供优化的排序库，支持大型数据集高效排序。",
                    "tag": ["排序算法", "并行计算", "基础题"],
                    "source": source
                })
            
            # 前缀和计算
            if ('前缀和' in content or 'prefix sum' in content or '扫描' in content):
                qna_list.append({
                    "question": f"如何在GPU上高效实现前缀和（扫描）操作？（参考{chapter}）",
                    "answer": "1. 算法：Hillis-Steele或Blelloch扫描算法。2. 实现步骤：并行计算部分和，递归计算块间和，合并结果。3. 优化：使用共享内存，减少全局内存访问。4. 沐曦适配：沐曦MX1提供优化的前缀和原语，可直接调用。",
                    "tag": ["前缀和", "并行算法", "基础题"],
                    "source": source
                })
            
            # 图算法
            if ('图算法' in content or 'graph algorithm' in content) and ('GPU' in content):
                qna_list.append({
                    "question": f"GPU上实现图算法有哪些挑战？如何优化？（参考{chapter}）",
                    "answer": "1. 挑战：不规则内存访问、负载不均衡、数据依赖。2. 优化方法：使用压缩稀疏行(CSR)格式，动态负载平衡，原子操作优化。3. 沐曦适配：沐曦MX1优化了原子操作性能，适合图算法实现。",
                    "tag": ["图算法", "并行计算", "加分题"],
                    "source": source
                })

        # 高级章节（ch13）：动态并行
        if chapter == 'ch13':
            # 动态并行
            if ('动态并行' in content or 'Dynamic Parallelism' in content) and '内核' in content:
                qna_list.append({
                    "question": f"什么是CUDA动态并行？有哪些关键限制？（参考{chapter}）",
                    "answer": "1. 定义：允许GPU父内核运行时启动子内核，无需CPU干预。2. 限制：嵌套深度≤6（沐曦建议≤3）；子内核不可访问父内核共享内存。3. 沐曦适配：编译需加-rdc=true启用设备代码重定位。",
                    "tag": ["动态并行", "高阶特性", "加分题"],
                    "source": source
                })
            
            # 新增：动态并行应用场景
            if ('动态并行' in content or 'Dynamic Parallelism' in content) and ('应用' in content or 'application' in content):
                qna_list.append({
                    "question": f"CUDA动态并行适合哪些应用场景？使用时有哪些注意事项？（参考{chapter}）",
                    "answer": "1. 适合场景：递归算法、自适应网格、任务分解等。2. 注意事项：避免过深嵌套，合理设置子内核大小，注意性能开销。3. 沐曦适配：沐曦MX1优化了动态并行性能，适合中等规模的嵌套调用。",
                    "tag": ["动态并行", "应用场景", "加分题"],
                    "source": source
                })
            
            # 流并行
            if ('流' in content or 'stream' in content) and ('并行' in content or 'parallel' in content):
                qna_list.append({
                    "question": f"CUDA流的作用是什么？如何使用多流实现并发执行？（参考{chapter}）",
                    "answer": "1. 作用：管理GPU上的异步操作，实现计算和数据传输重叠。2. 使用方法：创建多个流，在不同流中启动内核和内存传输，利用流间并行性。3. 沐曦适配：沐曦MX1支持16个并发流，推荐将工作负载均匀分配到多个流。",
                    "tag": ["CUDA流", "异步计算", "加分题"],
                    "source": source
                })
            
            # 新增：流优先级
            if ('流' in content or 'stream' in content) and ('优先级' in content or 'priority' in content):
                qna_list.append({
                    "question": f"CUDA流优先级有什么作用？如何设置？（参考{chapter}）",
                    "answer": "1. 作用：控制不同流的执行优先级，确保关键任务优先执行。2. 设置方法：使用cudaStreamCreateWithPriority()设置高、中、低优先级。3. 应用场景：实时应用、关键路径优化。4. 沐曦适配：沐曦MX1支持8级流优先级，可精细控制执行顺序。",
                    "tag": ["流优先级", "异步计算", "加分题"],
                    "source": source
                })
            
            # 事件同步
            if ('事件' in content or 'event' in content) and ('同步' in content or 'synchronization' in content):
                qna_list.append({
                    "question": f"CUDA事件如何用于性能测量和同步控制？（参考{chapter}）",
                    "answer": "1. 性能测量：使用cudaEventRecord标记时间点，通过cudaEventElapsedTime计算执行时间。2. 同步控制：利用cudaStreamWaitEvent实现流间依赖关系，控制执行顺序。3. 沐曦适配：沐曦MX1事件API兼容CUDA，支持高精度时间测量。",
                    "tag": ["CUDA事件", "性能测量", "加分题"],
                    "source": source
                })
            
            # 新增：多GPU编程
            if ('多GPU' in content or 'multi-GPU' in content):
                qna_list.append({
                    "question": f"CUDA多GPU编程的主要模式有哪些？如何实现GPU间通信？（参考{chapter}）",
                    "answer": "1. 主要模式：数据并行、模型并行、流水线并行。2. 通信方式：使用cudaMemcpyPeer()、P2P直接访问、NCCL库。3. 同步方法：使用事件同步或显式屏障。4. 沐曦适配：沐曦MX1支持NVLink高速互联，可实现低延迟多GPU通信。",
                    "tag": ["多GPU", "并行计算", "加分题"],
                    "source": source
                })

        # 机器学习加速章节（ch16）：CNN优化
        if chapter == 'ch16':
            # CNN优化
            if ('CNN' in content or '卷积神经网络' in content) and 'CUDA' in content:
                qna_list.append({
                    "question": f"如何用CUDA优化CNN的卷积层？沐曦GPU有哪些适配策略？（参考{chapter}）",
                    "answer": "1. 优化策略：用共享内存复用输入特征图和卷积核，采用3D线程块适配多通道。2. 沐曦适配：沐曦MX1 Tensor Core支持FP16加速，将数据转为FP16，用tl.dot指令提升吞吐量2-4倍。",
                    "tag": ["CNN优化", "机器学习", "加分题"],
                    "source": source
                })
            
            # 新增：CNN推理优化
            if ('推理' in content or 'inference' in content) and ('优化' in content or 'optimize' in content):
                qna_list.append({
                    "question": f"深度学习模型在GPU上推理时的主要优化策略有哪些？（参考{chapter}）",
                    "answer": "1. 模型优化：量化（INT8/INT4）、剪枝、知识蒸馏。2. 计算优化：算子融合、内存复用、Tensor Core加速。3. 并行策略：批处理、流水线并行。4. 沐曦适配：沐曦MX1支持INT8推理加速，性能提升4-8倍。",
                    "tag": ["推理优化", "深度学习", "加分题"],
                    "source": source
                })
            
            # 批标准化
            if ('批标准化' in content or 'batch normalization' in content) and ('优化' in content or 'optimize' in content):
                qna_list.append({
                    "question": f"如何在GPU上高效实现批标准化操作？（参考{chapter}）",
                    "answer": "1. 实现方法：使用共享内存计算均值和方差，采用分块规约算法。2. 优化技巧：合并均值方差计算与归一化操作，利用Welford算法提高数值稳定性。3. 沐曦适配：沐曦MX1支持快速共享内存规约，加速批标准化计算。",
                    "tag": ["批标准化", "深度学习", "加分题"],
                    "source": source
                })
            
            # 激活函数优化
            if ('激活函数' in content or 'activation function' in content) and ('GPU' in content):
                qna_list.append({
                    "question": f"GPU上常见激活函数的优化方法有哪些？（参考{chapter}）",
                    "answer": "1. ReLU优化：使用快速数学指令避免分支，处理负数输入。2. Sigmoid/Tanh优化：使用近似多项式或查找表提高计算效率。3. 沐曦适配：沐曦MX1提供专用激活函数指令，支持FP16/FP32快速计算。",
                    "tag": ["激活函数", "性能优化", "加分题"],
                    "source": source
                })
            
            # 新增：池化层优化
            if ('池化' in content or 'pooling' in content) and ('优化' in content or 'optimize' in content):
                qna_list.append({
                    "question": f"如何在GPU上优化CNN中的池化层实现？（参考{chapter}）",
                    "answer": "1. 最大池化：使用共享内存加载数据，避免多次访问全局内存。2. 平均池化：使用规约算法计算区域平均值。3. 优化技巧：合并池化与激活函数，使用特殊指令。4. 沐曦适配：沐曦MX1针对池化操作提供硬件加速，提升吞吐量。",
                    "tag": ["池化层", "CNN优化", "基础题"],
                    "source": source
                })
            
            # 新增：全连接层优化
            if ('全连接' in content or 'fully connected' in content) and ('优化' in content or 'optimize' in content):
                qna_list.append({
                    "question": f"如何在GPU上优化全连接层的实现？（参考{chapter}）",
                    "answer": "1. 矩阵乘法视角：将全连接层视为矩阵乘法，使用优化的GEMM实现。2. 内存优化：转置权重矩阵确保合并访问，使用混合精度计算。3. 稀疏优化：对稀疏权重使用特殊存储格式。4. 沐曦适配：沐曦MX1 Tensor Core可直接加速全连接层计算。",
                    "tag": ["全连接层", "深度学习", "基础题"],
                    "source": source
                })
            
        # 新增：其他高级章节支持（ch14-ch15, ch17-ch20）
        if chapter in ['ch14', 'ch15', 'ch17', 'ch18', 'ch19', 'ch20']:
            # CUDA图
            if ('CUDA图' in content or 'CUDA Graph' in content):
                qna_list.append({
                    "question": f"CUDA图的作用是什么？如何使用它优化工作负载？（参考{chapter}）",
                    "answer": "1. 作用：将一系列CUDA操作捕获为可重用的图，减少启动开销。2. 使用方法：定义图→捕获操作→实例化→执行。3. 优势：适合重复执行的工作负载，提升小任务性能。4. 沐曦适配：沐曦MX1完全支持CUDA图功能，可提升启动性能10倍以上。",
                    "tag": ["CUDA图", "性能优化", "加分题"],
                    "source": source
                })
            
            # 原子操作
            if ('原子操作' in content or 'atomic operation' in content):
                qna_list.append({
                    "question": f"CUDA中的原子操作有哪些类型？使用时如何优化性能？（参考{chapter}）",
                    "answer": "1. 常见类型：atomicAdd、atomicMax、atomicCAS等。2. 性能问题：可能导致序列化执行，成为性能瓶颈。3. 优化方法：使用共享内存减少原子操作次数，使用 warp-level primitives。4. 沐曦适配：沐曦MX1优化了原子操作性能，支持更丰富的原子函数集。",
                    "tag": ["原子操作", "并发控制", "基础题"],
                    "source": source
                })
            
            # CUDA编程最佳实践
            if ('最佳实践' in content or 'best practice' in content) and ('CUDA' in content):
                qna_list.append({
                    "question": f"CUDA编程的主要最佳实践有哪些？如何避免常见性能陷阱？（参考{chapter}）",
                    "answer": "1. 内存优化：合并访问、使用共享内存、避免局部内存。2. 计算优化：减少分支分化、使用合适的线程块大小、避免冗余计算。3. 工具使用：使用性能分析器识别瓶颈。4. 沐曦适配：遵循MX1架构指南，优化内存访问模式和计算密度。",
                    "tag": ["最佳实践", "性能优化", "基础题"],
                    "source": source
                })
            
            # CUDA动态并行
            if ('动态并行' in content or 'Dynamic Parallelism' in content):
                qna_list.append({
                    "question": f"CUDA动态并行的实现原理是什么？如何在实际项目中应用？（参考{chapter}）",
                    "answer": "1. 实现原理：通过设备侧运行时API，允许GPU内核动态启动子内核。2. 应用方式：递归算法实现、自适应任务分配、动态负载平衡。3. 注意事项：控制嵌套深度，合理管理资源。4. 沐曦适配：沐曦MX1支持完整的动态并行功能，性能与原生CUDA相当。",
                    "tag": ["动态并行", "高级特性", "加分题"],
                    "source": source
                })
        
        # 通用章节规则：适用于所有章节
        # CUDA错误处理
        if ('错误处理' in content or 'error handling' in content) and ('cudaGetLastError' in content or 'cudaError' in content):
            qna_list.append({
                "question": f"CUDA编程中如何进行错误处理？常用的错误检查宏如何实现？（参考{chapter}）",
                "answer": "1. 检查方法：使用cudaGetLastError()获取最近错误，或cudaPeekAtLastError()不清除错误标志。2. 宏实现：定义CHECK(call)宏，封装错误检查并输出详细信息。3. 沐曦适配：沐曦MX1错误码兼容CUDA，可直接使用相同的错误处理机制。",
                "tag": ["错误处理", "CUDA编程", "基础题"],
                "source": source
            })
        
        # 性能分析工具
        if ('性能分析' in content or 'profiler' in content) and ('nvprof' in content or 'Nsight' in content):
            qna_list.append({
                "question": f"CUDA程序性能分析的主要工具和指标有哪些？（参考{chapter}）",
                "answer": "1. 主要工具：nvprof命令行工具，Nsight Visual Studio/Systems GUI工具。2. 关键指标：内存带宽利用率、计算吞吐量、指令效率、SM利用率、分支效率。3. 沐曦适配：沐曦提供专用性能分析工具，支持类似的指标监控。",
                "tag": ["性能分析", "优化工具", "基础题"],
                "source": source
            })
        
        # 数据传输优化
        if ('数据传输' in content or 'data transfer' in content) and ('优化' in content or 'optimize' in content):
            qna_list.append({
                "question": f"如何优化CPU和GPU之间的数据传输？（参考{chapter}）",
                "answer": "1. 优化方法：使用分页锁定内存( pinned memory )，批量传输减少启动开销，使用异步传输与计算重叠。2. 实现技巧：合理组织数据结构，减少不必要的传输，使用统一内存(Unified Memory)。3. 沐曦适配：沐曦MX1支持统一内存管理，简化编程同时保持高性能。",
                "tag": ["数据传输", "性能优化", "基础题"],
                "source": source
            })
        
        # CUDA编译
        if ('编译' in content or 'compile' in content) and ('nvcc' in content or '编译选项' in content):
            qna_list.append({
                "question": f"NVCC编译器的主要编译阶段和常用编译选项有哪些？（参考{chapter}）",
                "answer": "1. 编译阶段：预处理→编译(主机代码)→编译(设备代码)→汇编→链接。2. 常用选项：-arch指定目标架构，-O优化级别，-rdc启用设备代码重定位，-g/-G调试选项。3. 沐曦适配：沐曦编译器支持类似选项，针对MX1架构优化了默认参数。",
                "tag": ["CUDA编译", "NVCC", "基础题"],
                "source": source
            })
        
        # 并行算法设计
        if ('并行算法' in content or 'parallel algorithm' in content) and ('设计' in content or 'design' in content):
            qna_list.append({
                "question": f"设计GPU并行算法时需要考虑哪些关键因素？（参考{chapter}）",
                "answer": "1. 任务划分：合理划分工作负载，确保线程间负载均衡。2. 内存访问：优化内存访问模式，减少全局内存访问，利用共享内存。3. 同步开销：最小化同步点数量，避免线程束分化。4. 沐曦适配：根据MX1架构特点调整线程块大小和共享内存使用。",
                "tag": ["并行算法", "算法设计", "基础题"],
                "source": source
            })
        
        # 新增通用规则：GPU调试技巧
        if ('调试' in content or 'debug' in content) and ('GPU' in content or 'CUDA' in content):
            qna_list.append({
                "question": f"CUDA程序调试的主要方法和工具是什么？（参考{chapter}）",
                "answer": "1. 调试工具：CUDA-GDB命令行调试器，Nsight Visual Studio Edition图形调试器。2. 调试技巧：使用printf输出，检查内存访问越界，使用断言。3. 常见错误：内存泄漏、未同步的数据访问、线程索引错误。4. 沐曦适配：沐曦提供兼容的调试工具链，支持所有标准调试功能。",
                "tag": ["GPU调试", "开发工具", "基础题"],
                "source": source
            })
        
        # 新增通用规则：GPU架构演进
        if ('架构' in content or 'architecture' in content) and ('演进' in content or 'evolution' in content):
            qna_list.append({
                "question": f"GPU架构的主要演进阶段有哪些？各代架构的核心改进是什么？（参考{chapter}）",
                "answer": "1. 主要阶段：Tesla、Fermi、Kepler、Maxwell、Pascal、Volta、Turing、Ampere。2. 核心改进：从固定功能到可编程着色器，从单精度到混合精度，从通用计算到AI加速。3. 沐曦适配：沐曦MX1融合了最新架构设计理念，提供高效的计算性能和AI加速能力。",
                "tag": ["GPU架构", "技术演进", "基础题"],
                "source": source
            })
        
        # 新增通用规则：CUDA内存分配策略
        if ('内存分配' in content or 'memory allocation' in content) and ('策略' in content or 'strategy' in content):
            qna_list.append({
                "question": f"CUDA编程中如何选择合适的内存分配策略？不同策略的优缺点是什么？（参考{chapter}）",
                "answer": "1. 策略选择：小数据使用主机内存+cudaMemcpy，大数据考虑统一内存，性能关键路径使用显式内存管理。2. 显式管理：精确控制数据传输，性能最优但编程复杂。3. 统一内存：简化编程但可能有性能开销。4. 沐曦适配：沐曦MX1优化了统一内存性能，平衡易用性和性能。",
                "tag": ["内存分配", "性能优化", "基础题"],
                "source": source
            })
        
        # 新增通用规则：GPU编程性能调优流程
        if ('性能调优' in content or 'performance tuning' in content) and ('流程' in content or 'workflow' in content):
            qna_list.append({
                "question": f"GPU程序性能调优的标准流程是什么？如何系统性地提升性能？（参考{chapter}）",
                "answer": "1. 调优流程：建立基准性能→性能分析识别瓶颈→针对瓶颈优化→验证优化效果。2. 瓶颈识别：使用profiler分析计算、内存、同步等方面的开销。3. 优化方向：算法优化、内存优化、计算优化、并行度优化。4. 沐曦适配：沐曦提供性能分析工具和最佳实践指南，加速调优过程。",
                "tag": ["性能调优", "开发流程", "基础题"],
                "source": source
            })
        
        # 新增通用规则：CUDA与OpenCL比较
        if ('CUDA' in content or 'OpenCL' in content) and ('比较' in content or 'comparison' in content):
            qna_list.append({
                "question": f"CUDA和OpenCL的主要区别是什么？如何选择适合的编程模型？（参考{chapter}）",
                "answer": "1. 主要区别：CUDA仅支持NVIDIA GPU，API简洁；OpenCL跨平台但API复杂。2. 性能差异：CUDA针对NVIDIA硬件优化更充分，性能通常更好。3. 生态系统：CUDA生态更丰富，工具链更成熟。4. 沐曦适配：沐曦同时支持CUDA兼容接口和OpenCL，保护开发者投资。",
                "tag": ["编程模型", "技术比较", "基础题"],
                "source": source
            })
    
    # 保存最终训练集
    with open(output_qna_path, 'w', encoding='utf-8') as f:
        json.dump(qna_list, f, ensure_ascii=False, indent=2)
    
    print(f"✅ 清洗完成！共生成{len(qna_list)}条问答对，保存至{output_qna_path}")

if __name__ == "__main__":
    extract_gpu_qna(
        raw_json_path="gpu_raw_json.json",  # 输入原始JSON
        output_qna_path="muxi_gpu_qna.json"  # 输出沐曦训练集
    )