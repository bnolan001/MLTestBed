using Microsoft.ML.Data;
using System;
using System.Collections.Generic;
using System.Text;

namespace NLP.BERT.MachineLearning.DataModel
{
    /// <summary>
    /// Represents the input data schema for BERT model predictions.  Names and sized like the layers of the model
    /// </summary>
    public class BertInput
    {
        [VectorType(1)]
        [ColumnName("unique_ids_raw_output___9:0")]
        public long[] UniqueIds { get; set; }

        [VectorType(1, 256)]
        [ColumnName("segment_ids:0")]
        public long[] SegmentIds { get; set; }

        [VectorType(1, 256)]
        [ColumnName("input_mask:0")]
        public long[] InputMask { get; set; }

        [VectorType(1, 256)]
        [ColumnName("input_ids:0")]
        public long[] InputIds { get; set; }
    }
}
