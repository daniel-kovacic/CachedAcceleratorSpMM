#ifndef HELPERS_H
#define HELPERS_H

// Struct to hold prepared sparse matrix data
template <typename TypeA>
struct AlignedCSR {
    // Aligned CSR Indices
    int* alignedRowOffsets;
    int alignedNonZeroElementsCount;
    int* alignedColumnIndices;
    int* shuffledAlignedColumnIndices;

    // Matrix Values
    TypeA* alignedAValues;
    TypeA* alignedAValuesTranspose;
    TypeA* alignedAValuesDecomposed;
};

// Function to process the CSR matrix
template <typename TypeA>
AlignedCSR<TypeA> AlignCSRMatrix(int numVectorRows, int vec_length, int PrecisionA, int scalingFactorA, int mmaKernelTileSize, int* rowOffsetsCSR, int* columnIndicesCSR, TypeA* A_values) {
    AlignedCSR<TypeA> prepared;

    // Step 1: Align CSR Indices
    prepared.alignedRowOffsets           = new int[numVectorRows * 2];
    prepared.alignedNonZeroElementsCount = 0;

    prepared.alignedRowOffsets[0] = prepared.alignedNonZeroElementsCount;
    for (int i = 1; i < numVectorRows + 1; i++) {
        int num_item = rowOffsetsCSR[i] - rowOffsetsCSR[i - 1];
        prepared.alignedNonZeroElementsCount += ((num_item + mmaKernelTileSize - 1) / mmaKernelTileSize) * mmaKernelTileSize;
        if (i != numVectorRows) prepared.alignedRowOffsets[i * 2] = prepared.alignedNonZeroElementsCount;
        prepared.alignedRowOffsets[i * 2 - 1] = prepared.alignedRowOffsets[i * 2 - 2] + num_item;
    }

    // Step 2: Initialize alignedColumnIndices and shuffledAlignedColumnIndices
    prepared.alignedColumnIndices         = new int[prepared.alignedNonZeroElementsCount];
    prepared.shuffledAlignedColumnIndices = new int[prepared.alignedNonZeroElementsCount];
    std::fill(prepared.alignedColumnIndices, prepared.alignedColumnIndices + prepared.alignedNonZeroElementsCount, -1);
    std::fill(prepared.shuffledAlignedColumnIndices, prepared.shuffledAlignedColumnIndices + prepared.alignedNonZeroElementsCount, -1);

    for (int i = 1; i < numVectorRows + 1; i++) {
        int offset_begin = rowOffsetsCSR[i - 1];
        int offset_end   = rowOffsetsCSR[i];
        for (int j = offset_begin; j < offset_end; j++) { prepared.alignedColumnIndices[prepared.alignedRowOffsets[(i - 1) * 2] + j - offset_begin] = columnIndicesCSR[j]; }
    }

    for (int i = 0; i < prepared.alignedNonZeroElementsCount / 8; i++) {
        for (int j = 0; j < 8; j++) { prepared.shuffledAlignedColumnIndices[i * 8 + (j % 2) * 4 + j / 2] = prepared.alignedColumnIndices[i * 8 + j]; }
    }

    // Step 4: Align A matrices
    prepared.alignedAValues           = new TypeA[prepared.alignedNonZeroElementsCount * scalingFactorA];
    prepared.alignedAValuesTranspose  = new TypeA[prepared.alignedNonZeroElementsCount * scalingFactorA];
    prepared.alignedAValuesDecomposed = new TypeA[prepared.alignedNonZeroElementsCount * scalingFactorA];
    std::fill(prepared.alignedAValues, prepared.alignedAValues + prepared.alignedNonZeroElementsCount * scalingFactorA, 0);
    std::fill(prepared.alignedAValuesTranspose, prepared.alignedAValuesTranspose + prepared.alignedNonZeroElementsCount * scalingFactorA, 0);
    std::fill(prepared.alignedAValuesDecomposed, prepared.alignedAValuesDecomposed + prepared.alignedNonZeroElementsCount * scalingFactorA, 0);

    for (int i = 1; i < numVectorRows + 1; i++) {
        int offset_begin = rowOffsetsCSR[i - 1] * scalingFactorA;
        int offset_end   = rowOffsetsCSR[i] * scalingFactorA;
        for (int j = offset_begin; j < offset_end; j++) { prepared.alignedAValues[prepared.alignedRowOffsets[(i - 1) * 2] * scalingFactorA + j - offset_begin] = A_values[j]; }
    }

    // Step 5: Perform transposition and decomposition based on precision
    unsigned char* alignedAValuesChar                     = reinterpret_cast<unsigned char*>(prepared.alignedAValues);
    unsigned char* alignedAValuesTransposeChar            = reinterpret_cast<unsigned char*>(prepared.alignedAValuesTranspose);
    unsigned char* alignedAValuesDecomposedChar           = reinterpret_cast<unsigned char*>(prepared.alignedAValuesDecomposed);
    unsigned short* aligned_values_short                  = reinterpret_cast<unsigned short*>(prepared.alignedAValues);
    unsigned short* aligned_values_transpose_short        = reinterpret_cast<unsigned short*>(prepared.alignedAValuesTranspose);
    unsigned short* decomposedAlignedTransposeValuesShort = reinterpret_cast<unsigned short*>(prepared.alignedAValuesDecomposed);

    // Handle different precisions
    if (PrecisionA == 8) {
        // Transpose for 8-bit precision
        for (int i = 0; i < prepared.alignedNonZeroElementsCount * vec_length; i += (mmaKernelTileSize * vec_length)) {
            for (int j = 0; j < mmaKernelTileSize; j++) {
                for (int v = 0; v < vec_length; v++) { alignedAValuesTransposeChar[i + v * mmaKernelTileSize + j] = alignedAValuesChar[i + j * vec_length + v]; }
            }
        }

        // Decompose if mmaKernelTileSize == 32
        if (mmaKernelTileSize == 32) {
            unsigned char mask = 15;
            for (int i = 0; i < prepared.alignedNonZeroElementsCount * vec_length; i += (mmaKernelTileSize * vec_length)) {
                for (int j = 0; j < mmaKernelTileSize * vec_length; j++) {
                    int intraCharOffsetLow  = (j % 2) * 4;
                    int intraCharOffsetHigh = ((j + 1) % 2) * 4;
                    alignedAValuesDecomposedChar[i + j / 2] |= ((alignedAValuesTransposeChar[i + j] & mask) << intraCharOffsetLow);
                    alignedAValuesDecomposedChar[i + (mmaKernelTileSize * vec_length) / 2 + j / 2] |= ((alignedAValuesTransposeChar[i + j] & (mask << 4)) >> intraCharOffsetHigh);
                }
            }
        }
    } else if (PrecisionA == 12 && mmaKernelTileSize == 32) {
        // Transpose for 12-bit precision
        for (int i = 0; i < prepared.alignedNonZeroElementsCount * vec_length; i += (mmaKernelTileSize * vec_length)) {
            for (int j = 0; j < mmaKernelTileSize; j++) {
                for (int v = 0; v < vec_length; v++) { aligned_values_transpose_short[i + v * mmaKernelTileSize + j] = aligned_values_short[i + j * vec_length + v]; }
            }
        }

        unsigned short mask = 15;
        for (int i = 0; i < prepared.alignedNonZeroElementsCount * vec_length; i += (mmaKernelTileSize * vec_length)) {
            for (int j = 0; j < mmaKernelTileSize * vec_length; j++) {
                if (j % 4 == 0) {
                    decomposedAlignedTransposeValuesShort[i + j / 4] |= (aligned_values_transpose_short[i + j] & mask);
                    decomposedAlignedTransposeValuesShort[i + (mmaKernelTileSize * vec_length) / 4 + j / 4] |= ((aligned_values_transpose_short[i + j] & (mask << 4)) >> 4);
                    decomposedAlignedTransposeValuesShort[i + 2 * (mmaKernelTileSize * vec_length) / 4 + j / 4] |= ((aligned_values_transpose_short[i + j] & (mask << 8)) >> 8);
                }
                if (j % 4 == 1) {
                    decomposedAlignedTransposeValuesShort[i + j / 4] |= ((aligned_values_transpose_short[i + j] & mask) << 4);
                    decomposedAlignedTransposeValuesShort[i + (mmaKernelTileSize * vec_length) / 4 + j / 4] |= (aligned_values_transpose_short[i + j] & (mask << 4));
                    decomposedAlignedTransposeValuesShort[i + 2 * (mmaKernelTileSize * vec_length) / 4 + j / 4] |= ((aligned_values_transpose_short[i + j] & (mask << 8)) >> 4);
                }
                if (j % 4 == 2) {
                    decomposedAlignedTransposeValuesShort[i + j / 4] |= ((aligned_values_transpose_short[i + j] & mask) << 8);
                    decomposedAlignedTransposeValuesShort[i + (mmaKernelTileSize * vec_length) / 4 + j / 4] |= ((aligned_values_transpose_short[i + j] & (mask << 4)) << 4);
                    decomposedAlignedTransposeValuesShort[i + 2 * (mmaKernelTileSize * vec_length) / 4 + j / 4] |= (aligned_values_transpose_short[i + j] & (mask << 8));
                }
                if (j % 4 == 3) {
                    decomposedAlignedTransposeValuesShort[i + j / 4] |= ((aligned_values_transpose_short[i + j] & mask) << 12);
                    decomposedAlignedTransposeValuesShort[i + (mmaKernelTileSize * vec_length) / 4 + j / 4] |= ((aligned_values_transpose_short[i + j] & (mask << 4)) << 8);
                    decomposedAlignedTransposeValuesShort[i + 2 * (mmaKernelTileSize * vec_length) / 4 + j / 4] |= ((aligned_values_transpose_short[i + j] & (mask << 8)) << 4);
                }
            }
        }
    } else if (PrecisionA == 12 && mmaKernelTileSize == 16) {
        unsigned char mask = 15;  // 0b00001111
        for (int i = 0; i < prepared.alignedNonZeroElementsCount * vec_length * 2; i += (mmaKernelTileSize * vec_length * 2)) {
            for (int j = 0; j < mmaKernelTileSize; j++) {
                for (int v = 0; v < vec_length * 2; v += 2) {
                    alignedAValuesDecomposedChar[i + j + (v / 2) * mmaKernelTileSize]                                    = alignedAValuesChar[i + j * vec_length * 2 + v];
                    alignedAValuesDecomposedChar[i + (mmaKernelTileSize * vec_length) + j + (v / 2) * mmaKernelTileSize] = alignedAValuesChar[i + j * vec_length * 2 + v + 1] & mask;
                }
            }
        }
    } else if (PrecisionA == 16 && mmaKernelTileSize == 32) {
        // Transpose for 16-bit precision
        for (int i = 0; i < prepared.alignedNonZeroElementsCount * vec_length; i += (mmaKernelTileSize * vec_length)) {
            for (int j = 0; j < mmaKernelTileSize; j++) {
                for (int v = 0; v < vec_length; v++) { aligned_values_transpose_short[i + v * mmaKernelTileSize + j] = aligned_values_short[i + j * vec_length + v]; }
            }
        }

        unsigned short mask = 15;
        for (int i = 0; i < prepared.alignedNonZeroElementsCount * vec_length; i += (mmaKernelTileSize * vec_length)) {
            for (int j = 0; j < mmaKernelTileSize * vec_length; j++) {
                if (j % 4 == 0) {
                    decomposedAlignedTransposeValuesShort[i + j / 4] |= (aligned_values_transpose_short[i + j] & mask);
                    decomposedAlignedTransposeValuesShort[i + (mmaKernelTileSize * vec_length) / 4 + j / 4] |= ((aligned_values_transpose_short[i + j] & (mask << 4)) >> 4);
                    decomposedAlignedTransposeValuesShort[i + 2 * (mmaKernelTileSize * vec_length) / 4 + j / 4] |= ((aligned_values_transpose_short[i + j] & (mask << 8)) >> 8);
                    decomposedAlignedTransposeValuesShort[i + 3 * (mmaKernelTileSize * vec_length) / 4 + j / 4] |= ((aligned_values_transpose_short[i + j] & (mask << 12)) >> 12);
                }
                if (j % 4 == 1) {
                    decomposedAlignedTransposeValuesShort[i + j / 4] |= ((aligned_values_transpose_short[i + j] & mask) << 4);
                    decomposedAlignedTransposeValuesShort[i + (mmaKernelTileSize * vec_length) / 4 + j / 4] |= (aligned_values_transpose_short[i + j] & (mask << 4));
                    decomposedAlignedTransposeValuesShort[i + 2 * (mmaKernelTileSize * vec_length) / 4 + j / 4] |= ((aligned_values_transpose_short[i + j] & (mask << 8)) >> 4);
                    decomposedAlignedTransposeValuesShort[i + 3 * (mmaKernelTileSize * vec_length) / 4 + j / 4] |= ((aligned_values_transpose_short[i + j] & (mask << 12)) >> 8);
                }
                if (j % 4 == 2) {
                    decomposedAlignedTransposeValuesShort[i + j / 4] |= ((aligned_values_transpose_short[i + j] & mask) << 8);
                    decomposedAlignedTransposeValuesShort[i + (mmaKernelTileSize * vec_length) / 4 + j / 4] |= ((aligned_values_transpose_short[i + j] & (mask << 4)) << 4);
                    decomposedAlignedTransposeValuesShort[i + 2 * (mmaKernelTileSize * vec_length) / 4 + j / 4] |= (aligned_values_transpose_short[i + j] & (mask << 8));
                }
                if (j % 4 == 3) {
                    decomposedAlignedTransposeValuesShort[i + j / 4] |= ((aligned_values_transpose_short[i + j] & mask) << 12);
                    decomposedAlignedTransposeValuesShort[i + (mmaKernelTileSize * vec_length) / 4 + j / 4] |= ((aligned_values_transpose_short[i + j] & (mask << 4)) << 8);
                    decomposedAlignedTransposeValuesShort[i + 2 * (mmaKernelTileSize * vec_length) / 4 + j / 4] |= ((aligned_values_transpose_short[i + j] & (mask << 8)) << 4);
                }
            }
        }
    } else if (PrecisionA == 16 && mmaKernelTileSize == 16) {
        for (int i = 0; i < prepared.alignedNonZeroElementsCount * vec_length * 2; i += (mmaKernelTileSize * vec_length * 2)) {
            for (int j = 0; j < mmaKernelTileSize; j++) {
                for (int v = 0; v < vec_length * 2; v += 2) {
                    alignedAValuesDecomposedChar[i + j + (v / 2) * mmaKernelTileSize]                                    = alignedAValuesChar[i + j * vec_length * 2 + v];
                    alignedAValuesDecomposedChar[i + (mmaKernelTileSize * vec_length) + j + (v / 2) * mmaKernelTileSize] = alignedAValuesChar[i + j * vec_length * 2 + v + 1];
                }
            }
        }
    } else if (PrecisionA == 4) {  // for 4-bit int
        unsigned char mask = 15;   // 0b00001111
        for (int i = 0; i < prepared.alignedNonZeroElementsCount * (vec_length / 2); i += (mmaKernelTileSize * (vec_length / 2))) {
            for (int j = 0; j < mmaKernelTileSize; j++) {
                for (int v = 0; v < vec_length / 2; v++) {
                    int intra_char_offset_0 = (j % 2) * 4;
                    int intra_char_offset_1 = ((j + 1) % 2) * 4;
                    alignedAValuesTransposeChar[i + mmaKernelTileSize * v + j / 2] |= ((alignedAValuesChar[i + j * (vec_length / 2) + v] & mask) << intra_char_offset_0);
                    alignedAValuesTransposeChar[i + mmaKernelTileSize * v + (mmaKernelTileSize / 2) + j / 2] |= ((alignedAValuesChar[i + j * (vec_length / 2) + v] & (mask << 4)) >> intra_char_offset_1);
                }
            }
        }
    } else {
        printf("Unsupported precision\n");
        exit(1);
    }
    return prepared;
}

#endif  // HELPER_H