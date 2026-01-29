using Microsoft.ML.Data;
using System;
using System.Collections.Generic;
using System.Text;

namespace NLP.BERT.MachineLearning.DataModel
{
    /// <summary>
    /// Represents the output data schema for BERT model predictions.  Names and sized like the layers of the model
    /// </summary>
    public class BertPredictions
    {
        [VectorType(1, 256)]
        [ColumnName("unstack:1")]
        public float[] EndLogits { get; set; }

        [VectorType(1, 256)]
        [ColumnName("unstack:0")]
        public float[] StartLogits { get; set; }

        [VectorType(1)]
        [ColumnName("unique_ids:0")]
        public long[] UniqueIds { get; set; }
    }
}
