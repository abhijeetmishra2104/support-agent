import { useId } from "react";
import { errorMessage, storeApi } from "../api/client.ts";
import { usePolling } from "../hooks/usePolling.ts";

interface CustomerPickerProps {
  value: number;
  onChange: (customerId: number) => void;
}

/** The demo customer for Chat and Memory. While the list is loading or unavailable, the
 * current customer stays selectable by id, so the rest of the app keeps working. */
export function CustomerPicker({ value, onChange }: CustomerPickerProps) {
  const id = useId();
  const customers = usePolling(() => storeApi.listCustomers(), null);
  const list = customers.data ?? [];
  const known = list.some((customer) => customer.id === value);

  return (
    <div className="customer-picker">
      <label htmlFor={id}>Customer</label>
      <select
        id={id}
        value={value}
        aria-busy={customers.loading}
        onChange={(event) => onChange(Number(event.target.value))}
      >
        {!known && <option value={value}>Customer #{value}</option>}
        {list.map((customer) => (
          <option key={customer.id} value={customer.id}>
            {customer.name} (#{customer.id})
          </option>
        ))}
      </select>
      {customers.error !== null && (
        <span className="picker-error" role="alert">
          Customer list unavailable: {errorMessage(customers.error)}{" "}
          <button type="button" onClick={customers.refresh}>
            Retry
          </button>
        </span>
      )}
    </div>
  );
}
