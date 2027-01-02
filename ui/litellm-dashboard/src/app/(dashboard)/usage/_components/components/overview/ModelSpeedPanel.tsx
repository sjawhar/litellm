import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { ChevronDown } from "lucide-react";
import { modelSpeedCall } from "@/components/networking";
import type { DailyActivityRequest } from "@/components/UsagePage/dailyActivityApi";

export default function ModelSpeedPanel({ request }: { request: DailyActivityRequest }) {
  const [open, setOpen] = useState(false);
  const options = {
    queryKey: ["modelSpeed", request.startTime, request.endTime, request.entityIds],
    queryFn: () => modelSpeedCall(request),
    enabled: open,
    staleTime: 60_000,
    refetchOnWindowFocus: false,
    retry: false,
  };
  const { data, isError } = useQuery(options);

  return (
    <section className="min-w-0 rounded-xl border bg-card text-sm">
      <button
        type="button"
        className="flex w-full items-center gap-2 px-5 py-4 text-left font-medium"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
      >
        Model speed
        <span className="text-xs font-normal text-muted-foreground">Output tokens/s and time to first token</span>
        <ChevronDown aria-hidden className={open ? "ml-auto size-4 rotate-180" : "ml-auto size-4"} />
      </button>
      {open && (
        <div className="px-5 pb-4">
          <p className="mb-3 text-xs text-muted-foreground">
            OTPS divides total output tokens by total time after the first token. TTFT averages the wait for the first
            token. Only successful, uncached streams with valid timings in retained logs count.
          </p>
          {isError && <p role="alert">Could not load model speed.</p>}
          {!isError && !data && <p role="status">Loading model speed…</p>}
          {!isError && data?.length === 0 && <p>No timed streams in this date range.</p>}
          {!isError && data && data.length > 0 && <SpeedTable rows={data} />}
        </div>
      )}
    </section>
  );
}

function SpeedTable({ rows }: { rows: Awaited<ReturnType<typeof modelSpeedCall>> }) {
  return (
    <div className="max-h-96 overflow-auto">
      <table aria-label="Model speed" className="w-full whitespace-nowrap text-right tabular-nums">
        <thead className="sticky top-0 bg-card text-xs text-muted-foreground">
          <tr>
            <th className="py-2 text-left">Model</th>
            <th className="pl-4">OTPS</th>
            <th className="pl-4">Avg TTFT</th>
            <th className="pl-4">Streams</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.model} className="border-t">
              <th scope="row" className="py-2 text-left font-medium">
                {row.model}
              </th>
              <td className="pl-4">{row.otps.toFixed(1)}</td>
              <td className="pl-4">{row.ttft_seconds.toFixed(2)} s</td>
              <td className="pl-4">{row.streams.toLocaleString()}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
