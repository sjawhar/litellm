CREATE TABLE IF NOT EXISTS "LiteLLM_RollupBatchLedger" (
    "batch_id" TEXT NOT NULL,
    "created_at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "LiteLLM_RollupBatchLedger_pkey" PRIMARY KEY ("batch_id")
);

CREATE INDEX IF NOT EXISTS "LiteLLM_RollupBatchLedger_created_at_idx" ON "LiteLLM_RollupBatchLedger"("created_at");
